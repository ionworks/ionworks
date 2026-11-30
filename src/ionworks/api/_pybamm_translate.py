"""Translate a local pybamm simulation into an Ionworks simulation request.

Everything produced here is data (model config, parameter JSON, protocol text):
no Python objects or code are sent to the server.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import functools
import inspect
from numbers import Number
from typing import TYPE_CHECKING, Any

from . import _pybamm_ucp as ucp

if TYPE_CHECKING:
    import pybamm


_POC_LIMIT = ucp._POC_LIMIT


def model_config(
    model: pybamm.BaseModel, structure: tuple | None = None
) -> dict[str, Any] | None:
    """Describe a built-in lithium-ion model by its class name and options.

    Only options that differ from the class defaults are included, so the same
    model always produces the same config. The server rebuilds the model from this
    config alone, so a model that is not built in, or was edited after construction,
    has no config and must be sent whole (see ``_pybamm_models.resolve_custom_model_id``).

    Parameters
    ----------
    model : pybamm.BaseModel
        The model passed to the simulation.
    structure : tuple, optional
        ``model_structure(model)``, when the caller has already computed it.

    Returns
    -------
    dict[str, Any] or None
        ``{"type": <class name>, "module": "lithium_ion", "options": {...}}``, or
        None when the model is not a built-in ``pybamm.lithium_ion`` model or was
        edited after construction (variables, equations, conditions or events).
    """
    import pybamm

    cls = type(model)
    if getattr(pybamm.lithium_ion, cls.__name__, None) is not cls:
        return None
    if structure is None:
        structure = model_structure(model)
    if structure != _fresh_structure(model):
        return None
    defaults = _default_options(cls)
    options = {
        key: _jsonable(value)
        for key, value in model.options.items()
        if value != defaults.get(key)
    }
    return {"type": cls.__name__, "module": "lithium_ion", "options": options}


@functools.cache
def _default_options(cls: type[pybamm.BaseModel]) -> dict[str, Any]:
    return dict(cls().options)


#: Structure of an unedited built-in model, by class and options. Building a model
#: and walking its expression trees is slow, and a sweep asks for the same one per run.
_fresh_structures: dict[tuple, tuple] = {}


def _fresh_structure(model: pybamm.BaseModel) -> tuple:
    """Structure of a newly built model of ``model``'s class and options."""
    cls = type(model)
    key = (cls, tuple(sorted((k, repr(v)) for k, v in model.options.items())))
    if key not in _fresh_structures:
        _fresh_structures[key] = model_structure(cls(options=dict(model.options)))
    return _fresh_structures[key]


def model_structure(model: pybamm.BaseModel) -> tuple:
    """Fingerprint what a model computes; equal for two models built alike."""
    return (
        {name: symbol.id for name, symbol in model.variables.items()},
        {var.id: eq.id for var, eq in model.rhs.items()},
        {var.id: eq.id for var, eq in model.algebraic.items()},
        {var.id: eq.id for var, eq in model.initial_conditions.items()},
        {
            var.id: {side: (expr.id, kind) for side, (expr, kind) in sides.items()}
            for var, sides in model.boundary_conditions.items()
        },
        sorted(
            (event.name, event.expression.id, event.event_type.value)
            for event in model.events
        ),
    )


def validate_model_events(model: pybamm.BaseModel) -> None:
    """Refuse events the protocol runner would silently discard.

    Built-in model events are handled by the protocol engine. Changed events and
    events on custom model classes cannot be preserved by that engine yet.
    """
    import pybamm

    cls = type(model)
    events = sorted(
        (event.name, event.expression.id, event.event_type.value)
        for event in model.events
    )
    if getattr(pybamm.lithium_ion, cls.__name__, None) is cls:
        supported = events == _fresh_structure(model)[-1]
    else:
        supported = not events
    if not supported:
        raise NotImplementedError(
            f"{_POC_LIMIT} unchanged built-in model events, or custom models "
            "without events. The protocol runner cannot preserve custom model "
            "events; express stop conditions in a pybamm.Experiment instead."
        )


def _jsonable(value: Any) -> Any:
    if isinstance(value, tuple | list):
        return [_jsonable(v) for v in value]
    return value


def parameters_json(parameter_values: pybamm.ParameterValues) -> dict[str, Any]:
    """Serialise parameter values to the JSON form the API accepts."""
    return parameter_values.to_json()


def temperatures(
    parameter_values: pybamm.ParameterValues,
    experiment: pybamm.Experiment | None = None,
    model: pybamm.BaseModel | None = None,
) -> tuple[float, float]:
    """Return the run's starting temperature and its ambient temperature, in °C.

    The server starts the cell and the ambient at one temperature, sent as the
    ``Temperature [°C]`` experiment parameter; an experiment that starts the cell
    elsewhere opens by moving the ambient (see ``_pybamm_ucp``). As in pybamm, an
    experiment whose steps all set one temperature runs at it, and a first step
    with a temperature starts the cell at it.

    Parameters
    ----------
    parameter_values : pybamm.ParameterValues
        Parameter values defining ``Initial temperature [K]`` and/or
        ``Ambient temperature [K]``.
    experiment : pybamm.Experiment, optional
        The simulation's experiment, if any.
    model : pybamm.BaseModel, optional
        The model, read for whether it uses the initial temperature at all.

    Returns
    -------
    tuple[float, float]
        ``(initial, ambient)`` in °C; ``ambient`` is the temperature between steps
        that set their own.

    Raises
    ------
    NotImplementedError
        If a temperature is not a constant, or a run without an experiment starts
        the cell away from the ambient temperature in a model that reads it.
    """
    values = {}
    for key in ("Initial temperature [K]", "Ambient temperature [K]"):
        if key not in parameter_values.keys():
            continue
        value = parameter_values[key]
        if not isinstance(value, Number):
            raise NotImplementedError(
                f"{_POC_LIMIT} a constant '{key}'; got {type(value).__name__}."
            )
        values[key] = float(value) - 273.15
    if not values:
        raise NotImplementedError(
            f"{_POC_LIMIT} parameter sets that define 'Initial temperature [K]'."
        )
    ambient = values.get(
        "Ambient temperature [K]", values.get("Initial temperature [K]")
    )
    initial = values.get("Initial temperature [K]", ambient)
    steps = experiment.steps if experiment is not None else []
    if steps:
        if len({step.temperature for step in steps}) == 1:
            ambient = ucp.step_temperature(steps[0], ambient)
        initial = ucp.step_temperature(steps[0], initial)
    if model is not None and not _reads_initial_temperature(model):
        initial = ambient
    if experiment is None and initial != ambient:
        raise NotImplementedError(
            f"{_POC_LIMIT} a solve without an experiment only when 'Initial "
            "temperature [K]' and 'Ambient temperature [K]' are equal, or the model "
            f"is isothermal; got {initial} °C and {ambient} °C. Use a "
            "pybamm.Experiment, or set both to the temperature you want."
        )
    return initial, ambient


def _reads_initial_temperature(model: pybamm.BaseModel) -> bool:
    """Whether a model's run depends on ``Initial temperature [K]``.

    An isothermal cell sits at the ambient temperature and never reads it, unless an
    electrode is composite: its initial state splits the lithium between the phases
    at that temperature.
    """
    options = getattr(model, "options", None) or {}
    phases = options.get("particle phases", "1")
    return options.get("thermal") != "isothermal" or any(
        p != "1" for p in (phases if isinstance(phases, tuple) else (phases,))
    )


def protocol_text(
    experiment: pybamm.Experiment | None,
    t_eval: Sequence[float] | None,
    parameter_values: pybamm.ParameterValues,
    model: pybamm.BaseModel | None = None,
) -> str:
    """Express what the simulation runs as PyBaMM experiment text.

    With an experiment, each cycle becomes a tuple of its step texts, in a list
    (``[("Discharge ...", "Rest ..."), ("Charge ...",)]``), so the server increments
    the cycle number where pybamm does. A run of identical cycles is sent as
    ``[(...)] * N``, so the server repeats one block rather than storing N copies.
    Without one, a plain ``solve(t_eval)`` under a constant ``"Current function
    [A]"`` becomes a single discharge, charge, or rest step lasting until the last
    ``t_eval`` time, or until the parameter set's voltage cut-off, as locally.

    Parameters
    ----------
    experiment : pybamm.Experiment or None
        The simulation's experiment, if any.
    t_eval : sequence of float or None
        Times passed to ``solve``; only the first and last are used.
    parameter_values : pybamm.ParameterValues
        Parameter values, read for the applied current of a plain solve, the
        temperatures and the cells in series.
    model : pybamm.BaseModel, optional
        The model, read for whether it uses the initial temperature.

    Returns
    -------
    str
        Experiment text: a list of cycle tuples (runs of identical ones as
        ``[(...)] * N``), or a single step for a plain solve. A run with what text
        cannot carry (a profile, termination, scheduled step or step temperature)
        gets UCP JSON instead (see ``_pybamm_ucp``).

    Raises
    ------
    ValueError
        If there is neither an experiment nor ``t_eval``.
    NotImplementedError
        If the current is neither constant nor a linear interpolant over time, or a
        step is neither text nor a current or power profile.
    """
    if experiment is not None:
        ucp.check_termination(experiment)
        initial, ambient = temperatures(parameter_values, experiment, model)
        if ucp.needs_protocol(experiment, ambient) or initial != ambient:
            cells = "Number of cells connected in series to make a battery"
            return ucp.protocol_json(
                ucp.experiment_protocol(
                    experiment,
                    ambient=ambient,
                    initial=initial,
                    cells_in_series=float(parameter_values.get(cells, 1)),
                )
            )
        lines = []
        for step in experiment.steps:
            description = getattr(step, "description", None)
            if not description or '"' in description:
                raise NotImplementedError(
                    f"{_POC_LIMIT} experiment steps written as text without "
                    f"quotes; got {step!r}."
                )
            lines.append(f'"{description}"')
        # Consecutive identical cycles go as ``[cycle] * N``, which the server keeps
        # as one repeated block rather than N copies of the same steps.
        runs = [
            (f"({', '.join(cycle)},)", n)
            for cycle, n in ucp.cycle_runs(lines, experiment.cycle_lengths)
        ]
        if len(runs) == 1 and runs[0][1] > 1:
            return f"[{runs[0][0]}] * {runs[0][1]}"
        items = [cycle if n == 1 else f"[{cycle}] * {n}" for cycle, n in runs]
        return f"[{', '.join(items)}]"

    if t_eval is None or len(t_eval) == 0:
        raise ValueError("A simulation without an experiment needs t_eval.")
    # The server always starts the model's clock at 0, so a later start would run
    # anything that depends on time (pybamm.t) over the wrong interval.
    if float(t_eval[0]) != 0:
        raise NotImplementedError(
            f"{_POC_LIMIT} t_eval starting at 0; got {float(t_eval[0])}. Solve from 0 "
            "and select the times you need from the solution."
        )
    duration = float(t_eval[-1])
    current = _required(parameter_values, "Current function [A]")
    if not isinstance(current, Number):
        return ucp.protocol_json(
            ucp.plain_solve_protocol(
                current,
                duration,
                _required(parameter_values, "Lower voltage cut-off [V]"),
                _required(parameter_values, "Upper voltage cut-off [V]"),
            )
        )
    current = float(current)
    # The server's protocol engine does not apply the model's voltage-limit events,
    # so the cut-off a local solve would stop at is written into the step.
    if current > 0:
        cutoff = _required(parameter_values, "Lower voltage cut-off [V]")
        return f"Discharge at {current} A for {duration} seconds or until {cutoff} V"
    if current < 0:
        cutoff = _required(parameter_values, "Upper voltage cut-off [V]")
        return f"Charge at {-current} A for {duration} seconds or until {cutoff} V"
    return f"Rest for {duration} seconds"


#: Longest protocol name sent; longer ones end in an ellipsis.
_MAX_NAME = 100


def protocol_name(experiment: pybamm.Experiment | None, protocol: str) -> str:
    """Name a protocol after what it does, e.g. ``"Discharge at 1C …; Rest … × 100"``.

    Parameters
    ----------
    experiment : pybamm.Experiment or None
        The simulation's experiment, if any.
    protocol : str
        The text from :func:`protocol_text`, used as is for a plain solve under a
        constant current.

    Returns
    -------
    str
        The first cycle's steps joined by ``"; "``, with ``× N`` when every cycle is
        that one, or the cycle count otherwise; at most ``_MAX_NAME`` characters.
    """
    if experiment is None:
        # A plain solve's protocol is its one step's text, unless it is UCP JSON.
        name = "Current profile (pybamm)" if protocol.startswith("{") else protocol
    else:
        lengths = list(experiment.cycle_lengths)
        steps = [
            ucp.profile_name(step) if ucp.is_profile_step(step) else step.description
            for step in experiment.steps
        ]
        first = steps[: lengths[0]]
        cycles = [
            steps[sum(lengths[:i]) : sum(lengths[: i + 1])] for i in range(len(lengths))
        ]
        name = "; ".join(first)
        if len(cycles) > 1:
            same = all(cycle == first for cycle in cycles)
            name += f" × {len(cycles)}" if same else f" … ({len(cycles)} cycles)"
    if len(name) > _MAX_NAME:
        name = name[: _MAX_NAME - 1].rstrip() + "…"
    return name


def _required(parameter_values: pybamm.ParameterValues, name: str) -> Any:
    """A parameter a solve without an experiment is built from, or a refusal."""
    if name not in parameter_values.keys():
        raise NotImplementedError(
            f"{_POC_LIMIT} a solve without an experiment only when the parameter set "
            f"defines {name!r}. Use a pybamm.Experiment instead."
        )
    return parameter_values[name]


def experiment_period(
    experiment: pybamm.Experiment | None,
) -> float | list[list[float | None]] | None:
    """Return the recording interval the experiment steps ask for, in seconds.

    The server samples at its own interval; a requested one is applied afterwards
    by resampling the result (``RemoteSolution``).

    Parameters
    ----------
    experiment : pybamm.Experiment or None
        The simulation's experiment, if any.

    Returns
    -------
    float, list of list of float or None, or None
        The period every step shares; None when no step sets one. When steps differ,
        one list per experiment cycle with one entry per step, None for a step that
        sets no period.

    Raises
    ------
    NotImplementedError
        If steps differ in period in an experiment with scheduled steps.
    """
    if experiment is None:
        return None
    periods = [None if s.period is None else float(s.period) for s in experiment.steps]
    if len(set(periods)) == 1:
        return periods[0]
    if any(step.start_time is not None for step in experiment.steps):
        # The rest up to a scheduled step can be a step of its own on Ionworks, so
        # the stored steps cannot be matched to the experiment's.
        raise NotImplementedError(
            f"{_POC_LIMIT} different recording intervals (period) on different steps "
            "only in an experiment without scheduled steps (start_time). Pass "
            "pybamm.Experiment(..., period=...) instead."
        )
    flat = iter(periods)
    return [[next(flat) for _ in range(n)] for n in experiment.cycle_lengths]


def apply_inputs(
    parameter_values: pybamm.ParameterValues, inputs: Mapping[str, Any] | None
) -> pybamm.ParameterValues:
    """Return a copy of the parameter values with ``solve(inputs=...)`` filled in.

    The inputs themselves are sent as the run's design parameters, which the server
    applies over the stored parameter values; this copy is for what the client
    derives itself (the plain-solve current, the temperature) and to check that
    every input parameter gets a value.

    Parameters
    ----------
    parameter_values : pybamm.ParameterValues
        Parameter values, possibly with ``"[input]"`` entries.
    inputs : mapping of str to number, optional
        The ``inputs`` passed to ``solve``.

    Returns
    -------
    pybamm.ParameterValues
        A copy without input parameters.

    Raises
    ------
    NotImplementedError
        If an input is not numeric or does not name an ``"[input]"`` parameter, or
        an input parameter is left without a value (e.g. one used inside an
        expression).
    """
    import pybamm

    values = parameter_values.copy()
    for name, value in (inputs or {}).items():
        if not isinstance(value, Number):
            raise NotImplementedError(
                f"{_POC_LIMIT} numeric inputs; got {name}={value!r}."
            )
        # pybamm only reads inputs for "[input]" entries, so a value for a fixed
        # parameter would change the remote run but not a local one.
        if name not in values.keys() or not isinstance(
            values[name], pybamm.InputParameter
        ):
            raise NotImplementedError(
                f"{_POC_LIMIT} inputs for parameters set to \"[input]\"; '{name}' is "
                "not one."
            )
        values[name] = value
    left = [
        name
        for name, value in values.items()
        if isinstance(value, pybamm.Symbol)
        and any(isinstance(node, pybamm.InputParameter) for node in value.pre_order())
    ]
    if left:
        raise NotImplementedError(
            f"{_POC_LIMIT} input parameters given in solve(inputs=...) by parameter "
            f"name; these have none: {', '.join(left)}."
        )
    return values


def parameter_set_soc(
    model: pybamm.BaseModel, parameter_values: pybamm.ParameterValues
) -> float:
    """Return the state of charge of the parameter set's initial concentrations.

    A local solve without ``initial_soc`` starts from those concentrations. The
    server starts from an SOC, which it turns into both electrodes' stoichiometries
    by the electrode state-of-health relation; the parameter set's cyclable lithium
    puts its own initial state on that relation, so the SOC of the negative
    electrode's stoichiometry reproduces both electrodes.

    Parameters
    ----------
    model : pybamm.BaseModel
        The model to be solved, whose options decide the electrode SOH relation.
    parameter_values : pybamm.ParameterValues
        Parameter values without input parameters.

    Returns
    -------
    float
        The initial state of charge, as a fraction between 0 and 1.

    Raises
    ------
    NotImplementedError
        If the model is not a full-cell lithium-ion model with one particle phase
        and a stoichiometry-based OCP (e.g. half-cell, composite or MSMR), the
        parameter set lacks what the electrode SOH calculation needs, or the
        initial state lies outside 0 to 100% SOC.
    """
    import pybamm
    from pybamm.models.full_battery_models.lithium_ion.util import (
        _initial_state_variant,
    )

    advice = "Pass initial_soc to solve() to choose the start state."
    if not isinstance(model, pybamm.lithium_ion.BaseModel) or (
        _initial_state_variant(model.options) != "standard"
    ):
        raise NotImplementedError(
            f"{_POC_LIMIT} starting from the parameter set's initial concentrations "
            "only for full-cell lithium-ion models with one particle phase per "
            f"electrode and no MSMR OCP. {advice}"
        )
    param = model.param
    negative = param.n.prim
    try:
        x_0, x_100, _, _ = pybamm.lithium_ion.get_min_max_stoichiometries(
            parameter_values, param=param, options=model.options
        )
        # The lithium-weighted average, as the electrode SOH relation counts it.
        x_init = parameter_values.evaluate(
            negative.n_Li_init * param.F / 3600 / negative.Q_init
        )
    except (KeyError, pybamm.SolverError) as exc:
        raise NotImplementedError(
            "Could not find the SOC of the parameter set's initial concentrations "
            f"({exc}). {advice}"
        ) from exc
    soc = float((x_init - x_0) / (x_100 - x_0))
    if not -1e-6 <= soc <= 1 + 1e-6:
        raise NotImplementedError(
            f"The parameter set's initial concentrations are at {soc:.1%} SOC, "
            f"outside the 0-100% a remote solve can start from. {advice}"
        )
    return min(max(soc, 0.0), 1.0)


#: The server's cell-level hysteresis state after each pybamm ``direction``.
_HYSTERESIS_STATES = {"charge": 1.0, "discharge": -1.0}


def initial_hysteresis_state(
    model: pybamm.BaseModel, direction: str | None
) -> float | None:
    """Return the cell's initial hysteresis state for pybamm's ``direction``.

    pybamm starts each hysteresis electrode on the OCP branch a charge or a discharge
    leaves it on; the server's cell-level state does the same from 1 (after a
    charge) or -1 (after a discharge). A model without an initial hysteresis state
    is unaffected by ``direction``, as in pybamm.

    Parameters
    ----------
    model : pybamm.BaseModel
        The model to be solved.
    direction : str or None
        ``"charge"``, ``"discharge"`` or None.

    Returns
    -------
    float or None
        The state to send, or None when there is nothing to set.

    Raises
    ------
    ValueError
        If ``direction`` is not ``"charge"``, ``"discharge"`` or None.
    """
    if direction is None:
        return None
    if direction not in _HYSTERESIS_STATES:
        raise ValueError(
            f"direction must be 'charge' or 'discharge'; got {direction!r}."
        )
    if not any("Initial hysteresis state" in p.name for p in model.parameters):
        return None
    return _HYSTERESIS_STATES[direction]


#: Solvers the server can rebuild from a serialized ``solver`` setting.
SERVER_SOLVERS = ("IDAKLUSolver", "AlgebraicSolver", "NonlinearSolver")


def simulation_settings(
    simulation: pybamm.Simulation, solver: pybamm.BaseSolver | None = None
) -> dict[str, Any]:
    """Serialize the numerics a simulation sets into a run's ``simulation_settings``.

    Only what differs from the model's defaults is sent; the server fills in the
    rest from the same defaults, as ``pybamm.Simulation`` does.

    Parameters
    ----------
    simulation : pybamm.Simulation
        The simulation to run.
    solver : pybamm.BaseSolver, optional
        Replaces the simulation's solver for this run, as in
        ``pybamm.Simulation.solve``.

    Returns
    -------
    dict[str, Any]
        Any of ``solver``, ``var_pts``, ``submesh_types``, ``spatial_methods`` and
        ``discretisation_kwargs`` in the flat serialized form; empty when all are the
        defaults.

    Raises
    ------
    NotImplementedError
        If the solver is not one the server can run, or the simulation sets a
        geometry.
    """
    import pybamm

    model = simulation._model
    if _geometry_key(simulation._geometry) != _geometry_key(model.default_geometry):
        raise NotImplementedError(
            f"{_POC_LIMIT} the model's default geometry; the server builds that one."
        )

    settings: dict[str, Any] = {}
    config = _solver_config(solver or simulation._solver)
    if config != _solver_config(model.default_solver):
        name = config["type"]
        if name not in SERVER_SOLVERS:
            raise NotImplementedError(
                f"{_POC_LIMIT} these solvers: {', '.join(SERVER_SOLVERS)}; got {name}."
            )
        settings["solver"] = config

    var_pts = _var_pts(simulation._var_pts)
    defaults = _var_pts(model.default_var_pts)
    changed = {k: v for k, v in var_pts.items() if defaults.get(k) != v}
    if changed:
        settings["var_pts"] = changed

    for key, items, default, serialise in (
        (
            "submesh_types",
            simulation._submesh_types,
            model.default_submesh_types,
            pybamm.Serialise.serialise_submesh_types,
        ),
        (
            "spatial_methods",
            simulation._spatial_methods,
            model.default_spatial_methods,
            pybamm.Serialise.serialise_spatial_methods,
        ),
    ):
        ours = serialise(dict(items))[key]
        theirs = serialise(dict(default))[key]
        changed = {d: v for d, v in ours.items() if theirs.get(d) != v}
        if changed:
            settings[key] = changed

    changed = {
        k: v
        for k, v in (simulation._discretisation_kwargs or {}).items()
        if _discretisation_defaults().get(k, inspect.Parameter.empty) != v
    }
    if changed:
        settings["discretisation_kwargs"] = changed
    return settings


@functools.cache
def _discretisation_defaults() -> dict[str, Any]:
    """``pybamm.Discretisation``'s own defaults, which the server starts from too."""
    import pybamm

    return {
        name: p.default
        for name, p in inspect.signature(pybamm.Discretisation).parameters.items()
    }


def _solver_config(solver: pybamm.BaseSolver) -> dict[str, Any]:
    config = solver.to_config()
    # Output variables are requested separately, per run.
    config.pop("output_variables", None)
    return config


def _var_pts(var_pts: Mapping[Any, int]) -> dict[str, int]:
    import pybamm

    return pybamm.Serialise.serialise_var_pts(dict(var_pts))["var_pts"]


def _geometry_key(geometry: Mapping[str, Any]) -> dict[str, Any]:
    """Compare geometries by structure: symbols by their id, which pybamm derives
    from what they compute."""
    return {
        domain: {
            str(variable): (
                {k: getattr(v, "id", v) for k, v in bounds.items()}
                if isinstance(bounds, Mapping)
                else getattr(bounds, "id", bounds)
            )
            for variable, bounds in variables.items()
        }
        for domain, variables in geometry.items()
    }
