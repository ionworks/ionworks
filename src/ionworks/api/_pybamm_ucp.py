"""Express a pybamm run as a UCP protocol.

Each profile becomes a ``DriveCycle`` step whose data travels inline under
``drive_cycles``, and every other step the UCP step it describes. The protocol keeps
the model's own events, as pybamm does.
"""

from __future__ import annotations

import hashlib
import json
from numbers import Number
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import pybamm

_POC_LIMIT = "Running pybamm simulations on Ionworks currently supports"

#: Profile step classes the protocol engine drives; each name is also its UCP mode.
_PROFILE_MODES = frozenset({"Current", "Power"})


def is_profile_step(step: Any) -> bool:
    """Whether an experiment step follows a time-series profile (a drive cycle)."""
    return bool(getattr(step, "is_drive_cycle", False))


def cycle_runs(items: list[Any], cycle_lengths: Any) -> list[tuple[list[Any], int]]:
    """Split ``items`` into cycles and group consecutive identical ones.

    Parameters
    ----------
    items : list
        One entry per experiment step, in order.
    cycle_lengths : iterable of int
        The experiment's step count per cycle.

    Returns
    -------
    list[tuple[list, int]]
        ``(cycle, count)`` per run, so a repeated cycle is sent once.
    """
    runs: list[tuple[list[Any], int]] = []
    for cycle in _split_cycles(items, cycle_lengths):
        if runs and runs[-1][0] == cycle:
            runs[-1] = (cycle, runs[-1][1] + 1)
        else:
            runs.append((cycle, 1))
    return runs


def _split_cycles(items: list[Any], cycle_lengths: Any) -> list[list[Any]]:
    """``items``, one entry per experiment step, split into the experiment's cycles."""
    starts = np.cumsum([0, *cycle_lengths])
    return [items[a:b] for a, b in zip(starts[:-1], starts[1:], strict=True)]


def check_termination(experiment: pybamm.Experiment) -> None:
    """Refuse an experiment ``termination`` the protocol engine cannot reproduce.

    Time and voltage limits are reproduced. pybamm checks a capacity termination
    after each cycle against that cycle's eSOH capacity, which the protocol engine
    cannot read.

    Raises
    ------
    NotImplementedError
        If the termination includes a capacity condition, or a time limit or a
        scheduled step alongside a profile step, which the engine would run past
        the limit.
    """
    if "capacity" in experiment.termination:
        raise NotImplementedError(
            f"{_POC_LIMIT} an experiment termination on time or voltage only (e.g. "
            f"termination='10 hours' or '2.5 V'); got "
            f"{experiment.termination_string!r}. pybamm checks capacity "
            "terminations against each cycle's eSOH capacity, which Ionworks cannot "
            "reproduce yet. Use a fixed number of cycles, or solve locally with "
            "IONWORKS_PYBAMM_LOCAL=1."
        )
    if any(map(is_profile_step, experiment.steps)) and (
        "time" in experiment.termination
        or any(step.start_time is not None for step in experiment.steps)
    ):
        # The engine sizes a drive-cycle step from its waveform alone, so a limit
        # that falls inside one would let the profile run on to its end.
        raise NotImplementedError(
            f"{_POC_LIMIT} a time termination or scheduled steps (start_time) only "
            "in experiments without current or power profile steps; drop them, or "
            "give the profile step a duration that ends where you want it to stop."
        )


#: What to do with a run Ionworks cannot express.
_RUN_LOCALLY = "or solve locally with ionworks.pybamm.configure(local=True)"


def check_steps(experiment: pybamm.Experiment) -> None:
    """Refuse experiment steps Ionworks would run differently, before any upload.

    Raises
    ------
    NotImplementedError
        If a step is not a current, C-rate, power, voltage, rest or custom step (a
        resistance step), ends on anything but voltage, current, C-rate or a custom
        termination, or sets ``skip_ok=False``, which pybamm turns into an error
        where Ionworks would skip the step.
    """
    import pybamm

    # The step and termination classes the server runs; ``_text_step`` converts them.
    steps = (
        pybamm.step.Current,
        pybamm.step.CRate,
        pybamm.step.Voltage,
        pybamm.step.Power,
        pybamm.step.CustomStepExplicit,
        pybamm.step.CustomStepImplicit,
    )
    terminations = (
        pybamm.step.VoltageTermination,
        pybamm.step.CurrentTermination,
        pybamm.step.CRateTermination,
        pybamm.step.CustomTermination,
    )
    for step in experiment.steps:
        if not isinstance(step, steps):
            raise NotImplementedError(
                f"Ionworks cannot run {type(step).__name__} steps yet; got {step!r}. "
                f"Use current, C-rate, power, voltage, rest or custom steps, "
                f"{_RUN_LOCALLY}."
            )
        for term in step.termination:
            if not isinstance(term, terminations):
                raise NotImplementedError(
                    f"Ionworks cannot end a step on {type(term).__name__} yet; step "
                    f"{step!r} has {term!r}. End it on voltage, current, C-rate or a "
                    "custom termination, "
                    f"{_RUN_LOCALLY}."
                )
        if not step.skip_ok:
            raise NotImplementedError(
                "Ionworks skips a step that is already finished when it starts, as "
                f"pybamm does by default, but step {step!r} sets skip_ok=False. "
                f"Drop skip_ok=False, {_RUN_LOCALLY}."
            )


def _end_variable(term: Any) -> str | None:
    """The UCP variable a voltage, current or C-rate termination ends on."""
    import pybamm

    for kind, variable in (
        (pybamm.step.VoltageTermination, "Voltage"),
        (pybamm.step.CurrentTermination, "Current"),
        (pybamm.step.CRateTermination, "C-rate"),
    ):
        if isinstance(term, kind):
            return variable
    return None


def step_ends(experiment: pybamm.Experiment) -> list[list[dict[str, str]]]:
    """pybamm's event name for each step's terminations, cycle by cycle.

    Each is keyed as the server records the end a step reached: by its variable and
    operator (``"Voltage <"`` for ``"Voltage < 2.5"``), or a custom termination by
    its name.

    Parameters
    ----------
    experiment : pybamm.Experiment
        The experiment.

    Returns
    -------
    list[list[dict[str, str]]]
        Per cycle, per step, ``{key: event name}``; a voltage termination pybamm
        ignores, on a step without a direction, is left out.
    """
    cycles = []
    for steps in _split_cycles(experiment.steps, experiment.cycle_lengths):
        cycle = []
        for step in steps:
            ends = {}
            for term in step.termination:
                name = term.get_event_name(step)
                if name is None:
                    continue
                if (variable := _end_variable(term)) is None:
                    ends[name.removesuffix(" [experiment]")] = name
                    continue
                operator = term.operator
                if operator is None:
                    operator = (
                        term._get_operator(step) if variable == "Voltage" else "<"
                    )
                ends[f"{variable} {operator}"] = name
            cycle.append(ends)
        cycles.append(cycle)
    return cycles


def next_starts(experiment: pybamm.Experiment) -> list[list[float | None]]:
    """When the scheduled step after each step starts, cycle by cycle.

    Parameters
    ----------
    experiment : pybamm.Experiment
        The experiment.

    Returns
    -------
    list[list[float | None]]
        Per cycle, per step, seconds from the experiment's first start; None for a
        step not followed by a scheduled one.
    """
    first = experiment.initial_start_time
    offsets = [
        None
        if step.next_start_time is None
        else (step.next_start_time - first).total_seconds()
        for step in experiment.steps
    ]
    return _split_cycles(offsets, experiment.cycle_lengths)


def _absorbs_padding(step: Any) -> bool:
    """Whether ``step`` is a rest with no end of its own, which rests on through the
    padding pybamm adds before a scheduled step."""
    kind = type(step).__name__.lower()
    rest = kind == "rest" or (
        "current" in kind
        and not is_profile_step(step)
        and getattr(step, "value", None) == 0
    )
    return rest and all(term.get_event_name(step) is None for term in step.termination)


def experiment_limits(
    experiment: pybamm.Experiment, cells_in_series: float
) -> dict[str, float]:
    """An experiment's ``termination`` on time, in seconds, and on voltage, as a cell
    voltage: pybamm compares it with the battery's, the engine with the cell's."""
    limits = {}
    if (time := experiment.termination.get("time")) is not None:
        limits["time"] = float(time)
    if (voltage := experiment.termination.get("voltage")) is not None:
        limits["voltage"] = voltage[0] / cells_in_series
    return limits


def step_temperature(step: Any, ambient: float) -> float:
    """The ambient temperature a step runs at, in °C."""
    if getattr(step, "temperature", None) is None:
        return ambient
    return float(step.temperature) - 273.15


def experiment_protocol(
    experiment: pybamm.Experiment,
    *,
    ambient: float,
    initial: float,
    cells_in_series: float = 1,
    variables: Any = None,
) -> dict[str, Any]:
    """Convert an experiment to a UCP protocol dict.

    Cycles become step blocks ending in ``Increment cycle number``, so the server
    counts cycles where pybamm does; a run of identical cycles is one block
    repeated. Terminations, step temperatures and scheduled steps are written into
    the protocol where pybamm applies them.

    Parameters
    ----------
    experiment : pybamm.Experiment
        The experiment.
    ambient : float
        The ambient temperature between steps, in °C.
    initial : float
        The run's starting temperature in °C; when it differs from ``ambient`` the
        protocol opens by ramping to ``ambient``.
    cells_in_series : float, optional
        Cells in series, since pybamm compares voltage terminations and step
        voltage cut-offs with the battery voltage and the engine reads the cell
        voltage.
    variables : dict, optional
        The model's variables, which custom steps and terminations are functions of;
        each is sent as the pybamm expression it gives. Needed only for those.

    Returns
    -------
    dict[str, Any]
        ``{"steps": [...], "drive_cycles": {name: [[t, value], ...]}}``, without
        ``drive_cycles`` when there is no profile.

    Raises
    ------
    NotImplementedError
        If a step is neither a constant current, C-rate, power, voltage, rest or
        custom step nor a current or power profile, or a step's termination has no
        UCP equivalent.
    """
    drive_cycles: dict[str, list[list[float]]] = {}
    keys = [_step_key(step) for step in experiment.steps]
    steps = dict(zip(keys, experiment.steps, strict=True))
    profiles: dict[Any, dict[str, Any]] = {}
    limits = experiment_limits(experiment, cells_in_series)
    limit = limits.get("voltage")
    # Every step converted so far, which a voltage hold takes its direction from.
    previous: list[dict[str, Any]] = []

    def convert_cycle(cycle: list[Any]) -> list[tuple[dict[str, Any], float]]:
        """A cycle's steps as UCP steps, each with its ambient temperature."""
        converted: list[dict[str, Any]] = []
        for key in cycle:
            step = steps[key]
            if is_profile_step(step):
                if key not in profiles:
                    profiles[key] = _profile_step(step, drive_cycles, cells_in_series)
                converted.append(profiles[key])
            else:
                converted.append(_text_step(step, previous, cells_in_series, variables))
            if step.period is not None:
                ((kind, params),) = converted[-1].items()
                resolution = {"period": float(step.period)}
                converted[-1] = {kind: {**params, "resolution": resolution}}
            previous.append(converted[-1])
        if limit is not None:
            converted = _track_minimum_voltage(converted, limit)
        return [
            (item, step_temperature(steps[key], ambient))
            for key, item in zip(cycle, converted, strict=True)
        ]

    if any(step.start_time is not None for step in experiment.steps):
        cycles = [
            list(zip(steps, convert_cycle(cycle), strict=True))
            for steps, cycle in zip(
                _split_cycles(experiment.steps, experiment.cycle_lengths),
                _split_cycles(keys, experiment.cycle_lengths),
                strict=True,
            )
        ]
        blocks = _scheduled_blocks(cycles, ambient, limit)
    else:
        # Each run converts once: a voltage hold opening a repeat must not take its
        # direction from the previous one.
        blocks = []
        for i, (cycle, n) in enumerate(
            cycle_runs(keys, experiment.cycle_lengths), start=1
        ):
            items = [
                ucp_step
                for step, temperature in convert_cycle(cycle)
                for ucp_step in _at_temperature(step, temperature, ambient)
            ]
            blocks.append(
                {
                    "name": f"Cycle block {i}",
                    "steps": [*items, _INCREMENT],
                    "repeat": n,
                }
            )
    time = limits.get("time")
    if time is not None:
        blocks = [
            {"name": "Experiment", "steps": blocks, "ends": [f"Duration > {time}"]}
        ]
    if initial != ambient:
        blocks = [_ramp(ambient), *blocks]
    if any(step.start_time is not None for step in experiment.steps):
        blocks.append({"name": _WINDOW_OVERRUN, "steps": ["End"]})
    if limit is not None:
        # The jump target must be a block; reaching it ends the run.
        blocks = [
            {
                "Control": {
                    "set_variable": [{"name": _MIN_VOLTAGE, "eval": _NO_VOLTAGE}]
                }
            },
            *blocks,
            {"name": _VOLTAGE_STOP, "steps": ["End"]},
        ]
    protocol: dict[str, Any] = {"steps": blocks}
    if drive_cycles:
        protocol["drive_cycles"] = drive_cycles
    return protocol


#: Ambient ramp rate [°C/min] standing in for pybamm's instant switch; a faster one
#: misses the setpoint to rounding.
_RAMP_RATE = 1e9

_INCREMENT = {"Increment cycle number": None}
_MIN_VOLTAGE = "VAR_CYCLE_MIN_VOLTAGE"
#: A cycle minimum no voltage limit is above.
_NO_VOLTAGE = "1e9"
_VOLTAGE_STOP = "Voltage termination"
#: The block a scheduled window jumps to when it ends before its last step starts.
_WINDOW_OVERRUN = "Scheduled window overrun"


#: The stored column ``outside_ramps`` tells ramp steps from pybamm's by.
AMBIENT_COLUMN = "Ambient temperature [degC]"


def _ramp(temperature: float) -> dict[str, Any]:
    return {
        "Ambient Temperature": {
            "temperature_setpoint": temperature,
            "temperature_ramp_rate": _RAMP_RATE,
        }
    }


def _at_temperature(
    step: dict[str, Any], temperature: float, ambient: float
) -> list[dict[str, Any]]:
    """``step`` run at ``temperature``, returning to ``ambient`` after.

    pybamm switches the ambient at a step's start; the engine ramps it, so the ramps
    are near-instant.
    """
    if temperature == ambient:
        return [step]
    return [_ramp(temperature), step, _ramp(ambient)]


def _running_minimum(start: str = _MIN_VOLTAGE) -> list[dict[str, str]]:
    """A step's ``set_variable`` folding its voltage into the minimum from ``start``.

    A skipped step's voltage is NaN, which ``min`` keeps only in first place.
    """
    return [{"name": _MIN_VOLTAGE, "eval": f"min({start}, min(Voltage))"}]


def _track_minimum_voltage(
    converted: list[dict[str, Any]], limit: float
) -> list[dict[str, Any]]:
    """Record a cycle's minimum voltage, and stop before a cycle once it is low.

    pybamm checks a voltage termination when a cycle ends, against that cycle's
    lowest voltage; the next cycle's first step makes the same check on entry.
    """
    tracked = []
    for i, step in enumerate(converted):
        ((kind, params),) = step.items()
        params = dict(params)
        # The first step starts the cycle's minimum afresh.
        params["set_variable"] = _running_minimum(_MIN_VOLTAGE if i else _NO_VOLTAGE)
        if not i:
            params["ends"] = [
                *(params.get("ends") or []),
                {
                    "type": "Variable",
                    "expression": f"{_MIN_VOLTAGE} <= {limit}",
                    "goto": _VOLTAGE_STOP,
                },
            ]
        tracked.append({kind: params})
    return tracked


def _scheduled_blocks(
    cycles: list[list[tuple[Any, tuple[dict[str, Any], float]]]],
    ambient: float,
    limit: float | None,
) -> list[Any]:
    """One block per scheduled window, with the cycles written out one by one.

    pybamm cuts each step before a scheduled one at its start time and rests through
    any gap, so a window is a block ending at the next start, closed by a rest. A
    window can span cycles, so they cannot be repeated blocks. pybamm stops the run
    when a window ends before its last step starts, so the steps before that one
    sit in a block that jumps to an ending block at the window's end.

    Parameters
    ----------
    cycles : list
        Per cycle, each pybamm step with its converted UCP step and temperature.
    ambient : float
        The ambient temperature between steps, in °C.
    limit : float or None
        The cell voltage termination, if any.
    """
    # (pybamm step, UCP step, temperature, whether it ends its cycle)
    flat = [
        (step, item, temperature, j == len(cycle) - 1)
        for cycle in cycles
        for j, (step, (item, temperature)) in enumerate(cycle)
    ]
    starts = [i for i, (step, *_) in enumerate(flat) if step.start_time]
    blocks: list[Any] = []
    for k, (first, stop) in enumerate(
        zip(starts, [*starts[1:], len(flat)], strict=True), start=1
    ):
        leading: list[Any] = []
        for _, item, temperature, ends_cycle in flat[first : stop - 1]:
            leading += _at_temperature(item, temperature, ambient)
            if ends_cycle:
                leading.append(_INCREMENT)
        _, last, temperature, ends_cycle = flat[stop - 1]
        name = f"Scheduled window {k}"
        if stop == len(flat):
            steps = [*leading, *_at_temperature(last, temperature, ambient)]
            blocks.append({"name": name, "steps": steps})
        else:
            gap = (flat[stop][0].start_time - flat[first][0].start_time).total_seconds()
            steps = []
            if leading:
                steps.append(
                    {
                        "name": f"{name} leading steps",
                        "steps": leading,
                        "ends": [{f"Duration > {gap}": {"goto": _WINDOW_OVERRUN}}],
                    }
                )
            block = {"name": name, "steps": steps, "ends": [f"Duration > {gap}"]}
            if temperature != ambient:
                steps.append(_ramp(temperature))
            ((kind, params),) = last.items()
            if _absorbs_padding(flat[stop - 1][0]):
                # A rest and its padding rest are one rest to the window's end.
                steps.append({"Rest": {**params, "duration": gap}})
            else:
                rest: dict[str, Any] = {"duration": gap}
                if limit is not None:
                    rest["set_variable"] = _running_minimum()
                steps += [last, {"Rest": rest}]
            # pybamm rests at the last step's temperature, as part of that step, so
            # the return to the ambient follows the window.
            blocks.append(block)
            if temperature != ambient:
                blocks.append(_ramp(ambient))
        if ends_cycle:
            blocks.append(_INCREMENT)
    return blocks


def _step_key(step: Any) -> Any:
    """What makes two experiment steps the same step.

    pybamm's own step equality leaves out the duration, and compares a profile by
    its printed, abbreviated array; a profile is compared by its exact data instead.
    """
    if not is_profile_step(step):
        return type(step).__name__, step.repr_args
    value = step.value
    return (
        type(step).__name__,
        np.asarray(value.x[0], dtype=float).tobytes(),
        np.asarray(value.y, dtype=float).tobytes(),
        float(step.duration),
        repr(step.termination),
        step.temperature,
        step.period,
    )


def check_t_interp(t_interp: Any, duration: float) -> list[float]:
    """Return ``t_interp`` sorted, refusing times outside ``[0, duration]`` as pybamm
    does.

    Raises
    ------
    pybamm.SolverError
        If a time is negative or past ``duration``.
    """
    import pybamm

    times = np.unique(np.asarray(t_interp, dtype=float))
    if times.size and (times[0] < 0 or times[-1] > duration):
        raise pybamm.SolverError(
            f"t_interp values must lie within the t_eval range [0, {duration}]; got "
            f"{times[0]} to {times[-1]}."
        )
    return times.tolist()


def with_t_interp(protocol: dict[str, Any], t_interp: list[float]) -> dict[str, Any]:
    """Return ``protocol`` with its last step, the solve, recording at ``t_interp``."""
    *opening, last = protocol["steps"]
    ((kind, params),) = last.items()
    step = {kind: {**params, "resolution": {"t_interp": t_interp}}}
    return {**protocol, "steps": [*opening, step]}


def plain_solve_protocol(
    current: Any,
    duration: float,
    ramp_to: float | None = None,
) -> dict[str, Any]:
    """Convert a plain solve to a UCP protocol dict.

    The step ends only at ``duration``: the model's own events, kept as a plain
    pybamm solve keeps them, stop it earlier (see :func:`protocol_json`).

    Parameters
    ----------
    current : float or pybamm.Symbol
        ``Current function [A]``: a constant, or an interpolant over time.
    duration : float
        The last ``t_eval`` time, in seconds.
    ramp_to : float, optional
        The ambient temperature in °C, when the cell starts elsewhere; the protocol
        then opens by ramping to it.

    Returns
    -------
    dict[str, Any]
        A one-step protocol, after any ramp, with a profile under ``drive_cycles``.

    Raises
    ------
    NotImplementedError
        If the current is not a linear interpolant over time alone, or does not
        start at 0 and reach ``duration`` (the solve would extrapolate it).
    """
    import pybamm

    opening = [] if ramp_to is None else [_ramp(ramp_to)]
    if isinstance(current, Number):
        return {"steps": [*opening, _value_step("Current", current, duration)]}
    if (
        not isinstance(current, pybamm.Interpolant)
        or len(current.children) != 1
        or not isinstance(current.children[0], pybamm.Time)
    ):
        raise NotImplementedError(
            f"{_POC_LIMIT} a time-varying 'Current function [A]' only as "
            "pybamm.Interpolant(t, I, pybamm.t); got "
            f"{type(current).__name__}. Use a pybamm.Experiment with "
            "pybamm.step.current(np.column_stack([t, I])) instead."
        )
    if current.interpolator != "linear":
        raise NotImplementedError(
            f"{_POC_LIMIT} a linear 'Current function [A]' interpolant; got "
            f"interpolator={current.interpolator!r}."
        )
    t = np.asarray(current.x[0], dtype=float)
    if t[0] != 0:
        raise NotImplementedError(
            f"{_POC_LIMIT} a 'Current function [A]' interpolant starting at t = 0; "
            f"it starts at {t[0]} s."
        )
    if duration > t[-1]:
        raise NotImplementedError(
            f"{_POC_LIMIT} a solve within the 'Current function [A]' interpolant's "
            f"time range; t_eval ends at {duration} s, past its last point at "
            f"{t[-1]} s, where pybamm would extrapolate. End t_eval at {t[-1]} s or "
            "extend the profile."
        )
    drive_cycles: dict[str, list[list[float]]] = {}
    step = _drive_cycle_step(current, "Current", duration, [], drive_cycles)
    return {"steps": [*opening, step], "drive_cycles": drive_cycles}


def controlled_solve_protocol(
    model: pybamm.BaseModel,
    mode: str,
    parameter: str,
    value: Any,
    duration: float,
    ramp_to: float | None = None,
) -> dict[str, Any]:
    """Convert a plain solve under an operating mode other than current to a UCP
    protocol dict.

    A constant voltage or power that pybamm's own control holds becomes a hold or a
    power step, which installs that control (see :func:`holds_constant`). Anything
    else, an edited control included, runs under the model's own equation for its
    current: the algebraic or differential law it holds, or the current it sets
    explicitly. As in :func:`plain_solve_protocol` the step ends only at
    ``duration``.

    Parameters
    ----------
    model : pybamm.BaseModel
        The model, read for its equation for the current.
    mode : str
        The model's ``"operating mode"`` option.
    parameter : str
        The parameter that mode reads, e.g. ``"Voltage function [V]"``.
    value : float or pybamm.Symbol
        That parameter's value.
    duration : float
        The last ``t_eval`` time, in seconds.
    ramp_to : float, optional
        The ambient temperature in °C, when the cell starts elsewhere; the protocol
        then opens by ramping to it.

    Returns
    -------
    dict[str, Any]
        A one-step protocol, after any ramp.
    """
    opening = [] if ramp_to is None else [_ramp(ramp_to)]
    if not holds_constant(model, mode, parameter, value):
        current = model.variables["Current [A]"]
        if current in model.algebraic:
            control, law = "Algebraic control", model.algebraic[current]
        elif current in model.rhs:
            control, law = "Differential control", model.rhs[current]
        else:
            control, law = "Current expression", current
        # The law is signed, so the direction only names the step.
        params = {"mode": control, "expression": _expression(law)}
        step = {"Discharge": {**params, "duration": duration, "ends": []}}
    elif mode == "voltage":
        params = {"mode": "Voltage", "value": float(value)}
        step = {"Charge": {**params, "duration": duration, "ends": []}}
    else:
        step = _value_step("Power", value, duration)
    return {"steps": [*opening, step]}


def holds_constant(
    model: pybamm.BaseModel, mode: str, parameter: str, value: Any
) -> bool:
    """Whether a plain solve holds a constant voltage or power exactly as pybamm's
    voltage or power operating mode builds it.
    """
    import pybamm

    if mode not in ("voltage", "power") or not isinstance(value, Number):
        return False
    voltage, current = model.variables["Voltage [V]"], model.variables["Current [A]"]
    law = model.algebraic.get(current)
    held = voltage if mode == "voltage" else voltage * current
    applied = pybamm.FunctionParameter(parameter, {"Time [s]": pybamm.t})
    return law is not None and law.id == (held - applied).id


def _value_step(mode: str, value: float, duration: float) -> dict[str, Any]:
    """A constant current or power step, signed as pybamm signs it; a rest at 0."""
    if value == 0:
        return {"Rest": {"duration": duration, "ends": []}}
    kind = "Discharge" if value > 0 else "Charge"
    params = {"mode": mode, "value": abs(float(value))}
    return {kind: {**params, "duration": duration, "ends": []}}


def protocol_json(
    protocol: dict[str, Any], *, experiment: bool, from_parameter_set: bool = False
) -> str:
    """Serialise a UCP protocol dict; JSON is YAML, which the server parses.

    The protocol keeps the model's own events as pybamm does: for an ``experiment``
    with the voltage cut-offs widened by 1 V, so its steps' voltage limits are met
    first, and for a plain solve unchanged. With ``from_parameter_set`` the run
    starts from the parameter values as sent, with no SOC set on them.
    """
    global_: dict[str, Any] = {"model_events": "experiment" if experiment else "solve"}
    if from_parameter_set:
        global_["initial_state_type"] = "parameter_set"
    protocol = {**protocol, "global": global_}
    return json.dumps(protocol, separators=(",", ":"))


def profile_name(step: Any) -> str:
    """Describe a profile step for a protocol name, e.g. ``"Current profile (60 s)"``."""
    return f"{type(step).__name__} profile ({float(step.duration):g} s)"


def _store(
    t: np.ndarray, y: np.ndarray, drive_cycles: dict[str, list[list[float]]]
) -> str:
    """Add a profile under a name derived from its content, and return the name.

    The server keeps drive cycles per organization by name and content, so a
    content name makes the same profile resolve to the same record.
    """
    data = np.column_stack([t, y]).astype(float)
    digest = hashlib.sha256(np.ascontiguousarray(data).tobytes()).hexdigest()[:12]
    name = f"pybamm-profile-{digest}"
    drive_cycles[name] = data.tolist()
    return name


def _drive_cycle_step(
    interpolant: Any,
    mode: str,
    duration: float,
    ends: list[str],
    drive_cycles: dict[str, list[list[float]]],
) -> dict[str, Any]:
    """A ``DriveCycle`` step over an interpolant's data, storing the data."""
    t = np.asarray(interpolant.x[0], dtype=float)
    y = np.asarray(interpolant.y, dtype=float).reshape(-1)
    params: dict[str, Any] = {"name": _store(t, y, drive_cycles), "mode": mode}
    # The step runs the whole profile unless it is told to stop sooner.
    if duration < t[-1]:
        params["duration"] = duration
    if ends:
        params["ends"] = ends
    return {"DriveCycle": params}


def _profile_step(
    step: Any, drive_cycles: dict[str, list[list[float]]], cells_in_series: float
) -> dict[str, Any]:
    """Convert a profile step to a ``DriveCycle`` step, storing its data."""
    mode = type(step).__name__
    if mode not in _PROFILE_MODES:
        raise NotImplementedError(
            f"{_POC_LIMIT} current and power profiles; got a "
            f"{mode.lower()} profile ({step!r})."
        )
    # pybamm has already repeated the profile to cover a longer duration, the way
    # it runs it; the interpolant holds exactly what is solved.
    ends = [_profile_end(term, step, cells_in_series) for term in step.termination]
    return _drive_cycle_step(step.value, mode, float(step.duration), ends, drive_cycles)


def _profile_end(term: Any, step: Any, cells_in_series: float) -> str:
    """A profile step's termination as a UCP end string."""
    import pybamm

    if isinstance(term, pybamm.step.CurrentTermination):
        # pybamm compares the signed current, the engine its magnitude; and the
        # engine drops current stop events on a current-controlled step.
        raise NotImplementedError(
            f"{_POC_LIMIT} profile steps ending on voltage only; step {step!r} "
            f"ends on {term!r}."
        )
    if not isinstance(term, pybamm.step.VoltageTermination) or term.operator is None:
        raise NotImplementedError(
            f"{_POC_LIMIT} profile steps ending on a voltage with an explicit '<' or "
            f"'>' (e.g. termination='< 2.5 V'); step {step!r} has {term!r}."
        )
    return f"Voltage {term.operator} {term.value / cells_in_series}"


def _text_step(
    step: Any,
    previous: list[dict[str, Any]],
    cells_in_series: float,
    variables: Any = None,
) -> dict[str, Any]:
    """Convert a constant-value or custom step to the UCP step it describes.

    A voltage cut-off is divided by the cells in series: pybamm compares it with
    the battery voltage, the engine with the cell's. A voltage hold is not, as
    pybamm holds the cell voltage. A custom step's control law and a custom
    termination are sent as the expressions their functions give on ``variables``.
    """
    import pybamm

    custom = _custom_control(step, variables)
    step_type = type(step).__name__.lower()
    value = None if custom else getattr(step, "value", None)
    if value is not None:
        if not isinstance(value, Number):
            raise NotImplementedError(
                f"{_POC_LIMIT} experiment steps with a constant value; got {step!r}."
            )
        value = abs(value)
    if custom is not None:
        mode = custom["mode"]
    elif "voltage" in step_type:
        mode = "Voltage"
    elif "current" in step_type:
        mode = "Current"
    elif "power" in step_type:
        mode = "Power"
    elif "crate" in step_type:
        mode = "C-rate"
    else:  # A rest: check_steps admits no other step.
        mode = "Current"

    if custom is not None:
        # The control law is signed, so the direction only names the step.
        direction = "Charge" if step.direction == "charge" else "Discharge"
    elif step_type == "rest" or (value == 0 and mode == "Current"):
        direction = "Rest"
    elif mode == "Voltage":
        direction = _last_direction(previous)
    else:
        direction = "Discharge" if step.direction == "discharge" else "Charge"

    duration = float(step.duration) if step.input_duration else None
    ends: list[Any] = []
    for term in step.termination:
        if isinstance(term, pybamm.step.CustomTermination):
            expression = term.get_event_expression(_require(variables, step), step)
            ends.append(
                {
                    "type": "Expression",
                    "name": term.name.removesuffix(" [experiment]"),
                    "expression": _expression(expression),
                }
            )
            continue
        variable = _end_variable(term)
        operator = term.operator
        if variable == "Current" and operator is not None:
            # pybamm compares the signed current, the engine its magnitude.
            raise NotImplementedError(
                f"{_POC_LIMIT} current terminations without '<' or '>' (e.g. "
                f"termination='50 mA'); step {step!r} has {term!r}."
            )
        if operator is None:
            if (mode == "Voltage" or custom is not None) and variable in (
                "Current",
                "C-rate",
            ):
                # pybamm stops these steps once the current's magnitude falls to it.
                operator = "<"
            elif mode != "Voltage" and variable == "Voltage":
                operator = term._get_operator(step)
                if operator is None:
                    # pybamm ignores it on a step without a direction.
                    continue
            else:
                raise NotImplementedError(
                    f"{_POC_LIMIT} step terminations whose direction is implied by "
                    f"the step; give {term!r} in {step!r} an explicit '<' or '>'."
                )
        threshold = term.value
        if variable == "Voltage":
            threshold /= cells_in_series
        ends.append(f"{variable} {operator} {threshold}")

    if direction == "Rest":
        return {"Rest": {"duration": duration, "ends": ends}}
    if custom is not None:
        return {direction: {**custom, "duration": duration, "ends": ends}}
    return {
        direction: {"mode": mode, "value": value, "duration": duration, "ends": ends}
    }


def _custom_control(step: Any, variables: Any) -> dict[str, Any] | None:
    """A custom step's UCP mode and control law, or None for any other step."""
    import pybamm

    if isinstance(step, pybamm.step.CustomStepExplicit):
        law = step.current_value_function(_require(variables, step))
        return {"mode": "Current expression", "expression": _expression(law)}
    if isinstance(step, pybamm.step.CustomStepImplicit):
        law = step.current_rhs_function(_require(variables, step))
        mode = f"{step.control.capitalize()} control"
        return {"mode": mode, "expression": _expression(law)}
    return None


def _require(variables: Any, step: Any) -> Any:
    if variables is None:
        raise ValueError(
            f"Converting {step!r} needs the model's variables, which its functions "
            "are evaluated on."
        )
    return variables


def _expression(symbol: Any) -> dict[str, Any]:
    """A pybamm expression in pybamm's Serialise format, which the server reads."""
    import pybamm
    from pybamm.expression_tree.operations.serialise import convert_symbol_to_json

    return convert_symbol_to_json(pybamm.convert_to_symbol(symbol))


def _last_direction(previous: list[dict[str, Any]]) -> str:
    """Direction of the last charge or discharge before a voltage hold, else Charge."""
    for step in reversed(previous):
        if "Charge" in step:
            return "Charge"
        if "Discharge" in step:
            return "Discharge"
    return "Charge"


#: Longest stored step that can be one of the temperature ramps above [s].
_RAMP_LONGEST = 1e-3


def outside_ramps(
    steps: np.ndarray, time: np.ndarray, ambient: np.ndarray
) -> np.ndarray | None:
    """Mark the stored rows that are not ambient temperature switches.

    pybamm switches the ambient temperature between two steps instantly, while a
    protocol ramps it in a step of its own (``_ramp``). Leaving those steps'
    microseconds of rows out keeps the stored steps one-to-one with pybamm's.

    Parameters
    ----------
    steps, time, ambient : numpy.ndarray
        The stored ``Step count``, ``Time [s]`` and ``Ambient temperature [degC]``.

    Returns
    -------
    numpy.ndarray or None
        A boolean mask of the rows to keep, or None when every row is kept.
    """
    bounds = np.r_[0, np.flatnonzero(np.diff(steps)) + 1, len(steps)]
    first, last = bounds[:-1], bounds[1:] - 1
    # A skipped step's single row has no ambient (NaN), and is a step of pybamm's.
    ramps = (np.abs(ambient[last] - ambient[first]) > 0) & (
        time[last] - time[first] < _RAMP_LONGEST
    )
    if not ramps.any():
        return None
    return np.repeat(~ramps, np.diff(bounds))
