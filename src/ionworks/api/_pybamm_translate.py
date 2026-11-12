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

if TYPE_CHECKING:
    import pybamm


_POC_LIMIT = "Running pybamm simulations on Ionworks currently supports"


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


def temperature_c(parameter_values: pybamm.ParameterValues) -> float:
    """Return the temperature the run happens at, in °C.

    The server sets both the initial and the ambient temperature to one value, so the
    two must be equal constants here; anything else would run differently remotely.

    Parameters
    ----------
    parameter_values : pybamm.ParameterValues
        Parameter values defining ``Initial temperature [K]`` and/or
        ``Ambient temperature [K]``.

    Returns
    -------
    float
        Temperature in °C.

    Raises
    ------
    NotImplementedError
        If a temperature is not a constant, or the two temperatures differ.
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
        values[key] = float(value)
    if not values:
        raise NotImplementedError(
            f"{_POC_LIMIT} parameter sets that define 'Initial temperature [K]'."
        )
    if len(set(values.values())) > 1:
        raise NotImplementedError(
            f"{_POC_LIMIT} runs where 'Initial temperature [K]' and "
            f"'Ambient temperature [K]' are equal; got {values}. Set both to the "
            "temperature you want."
        )
    return next(iter(values.values())) - 273.15


def protocol_text(
    experiment: pybamm.Experiment | None,
    t_eval: Sequence[float] | None,
    parameter_values: pybamm.ParameterValues,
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
        Parameter values, read for the applied current of a plain solve.

    Returns
    -------
    str
        Experiment text: a list of cycle tuples (runs of identical ones as
        ``[(...)] * N``), or a single step for a plain solve.

    Raises
    ------
    ValueError
        If there is neither an experiment nor ``t_eval``.
    NotImplementedError
        If the current is not constant, a step has no text form, or a step sets its
        own temperature or start time.
    """
    if experiment is not None:
        if experiment.termination:
            raise NotImplementedError(
                f"{_POC_LIMIT} experiments without a termination condition; got "
                f"termination={experiment.termination}."
            )
        lines = []
        for step in experiment.steps:
            if getattr(step, "start_time", None) is not None:
                raise NotImplementedError(
                    f"{_POC_LIMIT} experiments without scheduled steps; step "
                    f"{step!r} has start_time={step.start_time}."
                )
            if getattr(step, "temperature", None) is not None:
                raise NotImplementedError(
                    f"{_POC_LIMIT} experiment steps at the parameter set's "
                    f"temperature; step {step!r} sets its own temperature."
                )
            description = getattr(step, "description", None)
            if not description or '"' in description:
                raise NotImplementedError(
                    f"{_POC_LIMIT} experiment steps written as text without "
                    f"quotes; got {step!r}."
                )
            lines.append(f'"{description}"')
        cycles, start = [], 0
        for length in experiment.cycle_lengths:
            cycles.append(f"({', '.join(lines[start : start + length])},)")
            start += length
        # Consecutive identical cycles go as ``[cycle] * N``, which the server keeps
        # as one repeated block rather than N copies of the same steps.
        runs: list[list[Any]] = []
        for cycle in cycles:
            if runs and runs[-1][0] == cycle:
                runs[-1][1] += 1
            else:
                runs.append([cycle, 1])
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
        raise NotImplementedError(
            f"{_POC_LIMIT} a constant 'Current function [A]' without an experiment; "
            f"got {type(current).__name__}. Use a pybamm.Experiment instead."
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
        The text from :func:`protocol_text`, used as is for a plain solve.

    Returns
    -------
    str
        The first cycle's steps joined by ``"; "``, with ``× N`` when every cycle is
        that one, or the cycle count otherwise; at most ``_MAX_NAME`` characters.
    """
    if experiment is None:
        name = protocol
    else:
        lengths = list(experiment.cycle_lengths)
        steps = [step.description for step in experiment.steps]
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


def experiment_period(experiment: pybamm.Experiment | None) -> float | None:
    """Return the recording interval every experiment step asks for, in seconds.

    The server samples at its own interval; a requested one is applied afterwards
    by resampling the result (``RemoteSolution``).

    Parameters
    ----------
    experiment : pybamm.Experiment or None
        The simulation's experiment, if any.

    Returns
    -------
    float or None
        The shared period, or None when no step sets one.

    Raises
    ------
    NotImplementedError
        If steps ask for different periods, or only some steps set one.
    """
    if experiment is None:
        return None
    periods = {step.period for step in experiment.steps}
    if periods == {None}:
        return None
    if len(periods) > 1:
        raise NotImplementedError(
            f"{_POC_LIMIT} one recording interval for every experiment step; got "
            f"{sorted(periods, key=lambda p: (p is None, p))}. Pass "
            "pybamm.Experiment(..., period=...) instead of per-step periods."
        )
    return float(periods.pop())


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
