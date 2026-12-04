"""Express a pybamm run with a time-varying profile as a UCP protocol.

PyBaMM experiment text cannot carry a profile, so a run with one is sent as a UCP
protocol instead: each profile becomes a ``DriveCycle`` step whose data travels
inline under ``drive_cycles``, and every other step is converted as the server's
PyBaMM-text parser converts it. Runs without a profile keep the text form.
"""

from __future__ import annotations

from collections.abc import Mapping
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
    start = 0
    for length in cycle_lengths:
        cycle = items[start : start + length]
        start += length
        if runs and runs[-1][0] == cycle:
            runs[-1] = (cycle, runs[-1][1] + 1)
        else:
            runs.append((cycle, 1))
    return runs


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
        If a step is not a current, C-rate, power, voltage or rest step (a custom or
        resistance step), ends on anything but voltage, current or C-rate (a custom
        termination), or sets ``skip_ok=False``, which pybamm turns into an error
        where Ionworks would skip the step.
    """
    import pybamm

    # The step and termination classes the server runs; ``_text_step`` converts them.
    steps = (
        pybamm.step.Current,
        pybamm.step.CRate,
        pybamm.step.Voltage,
        pybamm.step.Power,
    )
    terminations = (
        pybamm.step.VoltageTermination,
        pybamm.step.CurrentTermination,
        pybamm.step.CRateTermination,
    )
    for step in experiment.steps:
        if not isinstance(step, steps):
            raise NotImplementedError(
                f"Ionworks cannot run {type(step).__name__} steps yet; got {step!r}. "
                f"Use current, C-rate, power, voltage or rest steps, {_RUN_LOCALLY}."
            )
        for term in step.termination:
            if not isinstance(term, terminations):
                raise NotImplementedError(
                    f"Ionworks cannot end a step on {type(term).__name__} yet; step "
                    f"{step!r} has {term!r}. End it on voltage, current or C-rate, "
                    f"{_RUN_LOCALLY}."
                )
        if not step.skip_ok:
            raise NotImplementedError(
                "Ionworks skips a step that is already finished when it starts, as "
                f"pybamm does by default, but step {step!r} sets skip_ok=False. "
                f"Drop skip_ok=False, {_RUN_LOCALLY}."
            )


def needs_protocol(experiment: pybamm.Experiment, ambient: float) -> bool:
    """Whether an experiment has anything experiment text cannot carry.

    Parameters
    ----------
    experiment : pybamm.Experiment
        The experiment.
    ambient : float
        The ambient temperature between steps, in °C.

    Returns
    -------
    bool
        True for a termination, a profile or scheduled step, a step at its own
        temperature, a step not written as text, a power step ending on a voltage
        without an operator, a current cut-off with one, or a recording interval
        (``period``).
    """
    return bool(experiment.termination) or any(
        is_profile_step(step)
        or not step.description
        or _power_to_voltage(step)
        or _signed_current_end(step)
        or step.period is not None
        or step.start_time is not None
        or step_temperature(step, ambient) != ambient
        for step in experiment.steps
    )


def _power_to_voltage(step: Any) -> bool:
    """Whether a power step ends on a voltage whose operator comes from its direction."""
    return type(step).__name__ == "Power" and any(
        type(term).__name__ == "VoltageTermination" and term.operator is None
        for term in step.termination
    )


def _signed_current_end(step: Any) -> bool:
    """Whether a step ends on a current with an operator, which pybamm compares by
    sign and the server's text parser by magnitude."""
    return any(
        type(term).__name__ == "CurrentTermination" and term.operator is not None
        for term in step.termination
    )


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
    cutoffs: Mapping[str, float] | None = None,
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
    cutoffs : Mapping[str, float], optional
        A custom model's voltage cut-offs by step direction, written into each step
        with no voltage end of its own (see :func:`with_cutoffs`).

    Returns
    -------
    dict[str, Any]
        ``{"steps": [...], "drive_cycles": {name: [[t, value], ...]}}``, without
        ``drive_cycles`` when there is no profile.

    Raises
    ------
    NotImplementedError
        If a step is neither a constant current, C-rate, power, voltage or rest step
        nor a current or power profile, or a step's termination has no UCP
        equivalent.
    """
    drive_cycles: dict[str, list[list[float]]] = {}
    keys = [_step_key(step) for step in experiment.steps]
    steps = dict(zip(keys, experiment.steps, strict=True))
    profiles: dict[Any, dict[str, Any]] = {}
    voltage = experiment.termination.get("voltage")
    limit = None if voltage is None else voltage[0] / cells_in_series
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
                converted.append(_text_step(step, previous, cells_in_series))
            converted[-1] = with_cutoffs(converted[-1], cutoffs)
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
        cycles = []
        start = 0
        for length in experiment.cycle_lengths:
            cycles.append(
                list(
                    zip(
                        experiment.steps[start : start + length],
                        convert_cycle(keys[start : start + length]),
                        strict=True,
                    )
                )
            )
            start += length
        blocks = _scheduled_blocks(cycles, ambient, limit)
    else:
        # Each run converts once, as the server parses ``[(...)] * N``: a voltage
        # hold opening a repeat must not take its direction from the previous one.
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
    time = experiment.termination.get("time")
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
            if kind == "Rest" and not params.get("ends"):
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
    lower_cutoff: float | None,
    upper_cutoff: float | None,
    ramp_to: float | None = None,
) -> dict[str, Any]:
    """Convert a plain solve to a UCP protocol dict.

    Parameters
    ----------
    current : float or pybamm.Symbol
        ``Current function [A]``: a constant, or an interpolant over time.
    duration : float
        The last ``t_eval`` time, in seconds.
    lower_cutoff, upper_cutoff : float or None
        The voltage cut-offs that end a local solve, written into the step because
        the protocol engine does not apply the model's voltage events; None for a
        direction the model has no cut-off for.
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
        if current == 0:
            step = {"Rest": {"duration": duration, "ends": []}}
        else:
            kind, cutoff, end = (
                ("Discharge", lower_cutoff, f"Voltage < {lower_cutoff}")
                if current > 0
                else ("Charge", upper_cutoff, f"Voltage > {upper_cutoff}")
            )
            value = abs(float(current))
            step = {
                kind: {
                    "mode": "Current",
                    "value": value,
                    "duration": duration,
                    "ends": [] if cutoff is None else [end],
                }
            }
        return {"steps": [*opening, step]}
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
    step = _drive_cycle_step(
        current,
        "Current",
        duration,
        [
            end
            for end, cutoff in (
                (f"Voltage < {lower_cutoff}", lower_cutoff),
                (f"Voltage > {upper_cutoff}", upper_cutoff),
            )
            if cutoff is not None
        ],
        drive_cycles,
    )
    return {"steps": [*opening, step], "drive_cycles": drive_cycles}


def protocol_json(protocol: dict[str, Any]) -> str:
    """Serialise a UCP protocol dict; JSON is YAML, which the server parses."""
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
    step: Any, previous: list[dict[str, Any]], cells_in_series: float
) -> dict[str, Any]:
    """Convert a constant-value step as the server's PyBaMM-text parser does.

    A voltage cut-off is divided by the cells in series: pybamm compares it with
    the battery voltage, the engine with the cell's. A voltage hold is not, as
    pybamm holds the cell voltage.
    """
    step_type = type(step).__name__.lower()
    value = getattr(step, "value", None)
    if value is not None:
        if not isinstance(value, Number):
            raise NotImplementedError(
                f"{_POC_LIMIT} experiment steps with a constant value; got {step!r}."
            )
        value = abs(value)
    if "voltage" in step_type:
        mode = "Voltage"
    elif "current" in step_type:
        mode = "Current"
    elif "power" in step_type:
        mode = "Power"
    elif "crate" in step_type:
        mode = "C-rate"
    else:  # A rest: check_steps admits no other step.
        mode = "Current"

    if step_type == "rest" or (value == 0 and mode == "Current"):
        direction = "Rest"
    elif mode == "Voltage":
        direction = _last_direction(previous)
    else:
        direction = "Discharge" if step.direction == "discharge" else "Charge"

    duration = float(step.duration) if step.input_duration else None
    ends = []
    for term in step.termination:
        variable = type(term).__name__.lower().replace("termination", "").capitalize()
        if variable == "Crate":
            variable = "C-rate"
        operator = term.operator
        if variable == "Current" and operator is not None:
            # pybamm compares the signed current, the engine its magnitude.
            raise NotImplementedError(
                f"{_POC_LIMIT} current terminations without '<' or '>' (e.g. "
                f"termination='50 mA'); step {step!r} has {term!r}."
            )
        if operator is None:
            if mode == "Voltage" and variable in ("Current", "C-rate"):
                operator = "<"
            elif mode != "Voltage" and variable == "Voltage":
                operator = ">" if direction == "Charge" else "<"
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
    return {
        direction: {"mode": mode, "value": value, "duration": duration, "ends": ends}
    }


def with_cutoffs(
    item: dict[str, Any], cutoffs: Mapping[str, float] | None
) -> dict[str, Any]:
    """``item``, ending at a custom model's voltage cut-offs unless it ends on voltage.

    A charge or discharge step gets its direction's cut-off. A profile can change
    direction mid-step, so it gets both, as a local solve stops at either event.
    """
    if not cutoffs:
        return item
    ((kind, params),) = item.items()
    ends = list(params.get("ends") or [])
    on_voltage = any(
        isinstance(end, str) and end.startswith("Voltage ") for end in ends
    )
    if kind == "Rest" or params.get("mode") == "Voltage" or on_voltage:
        return item
    directions = (
        ("discharge", "charge")
        if kind == "DriveCycle"
        else ("discharge" if kind == "Discharge" else "charge",)
    )
    added = [
        f"Voltage {'<' if direction == 'discharge' else '>'} {cutoffs[direction]}"
        for direction in directions
        if direction in cutoffs
    ]
    if not added:
        return item
    return {kind: {**params, "ends": [*ends, *added]}}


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
