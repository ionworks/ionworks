"""Translate a local pybamm simulation into an Ionworks simulation request.

Everything produced here is data (model config, parameter JSON, protocol text):
no Python objects or code are sent to the server.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import copy
import functools
import inspect
import json
import math
from numbers import Number
from typing import TYPE_CHECKING, Any

from . import _pybamm_ucp as ucp

if TYPE_CHECKING:
    import pybamm


_POC_LIMIT = ucp._POC_LIMIT

#: The pybamm model families whose built-in models the server rebuilds from a config.
_FAMILIES = ("lithium_ion", "equivalent_circuit", "lead_acid", "sodium_ion")
#: What the protocol engine drives and records in every model it runs.
_BATTERY_VARIABLES = ("Current [A]", "Voltage [V]")


def check_model_family(model: pybamm.BaseModel) -> None:
    """Refuse a model Ionworks does not run yet.

    Any battery model runs, of any chemistry: the protocol engine drives its
    ``Current [A]`` and records its ``Voltage [V]``, so a model without them is
    refused.

    Parameters
    ----------
    model : pybamm.BaseModel
        The model passed to the simulation.

    Raises
    ------
    NotImplementedError
        If the model defines no ``Current [A]`` or ``Voltage [V]``.
    """
    missing = [name for name in _BATTERY_VARIABLES if name not in model.variables]
    if missing:
        raise NotImplementedError(
            f"{type(model).__name__} defines no {' or '.join(map(repr, missing))}; "
            "only battery models run on Ionworks. Run locally with "
            "ionworks.pybamm.configure(local=True)."
        )


def sets_soc(model: pybamm.BaseModel) -> bool:
    """Whether the server sets the model's initial state from an SOC.

    Custom initial-state hooks do not survive upload, so models with them start
    from their parameter values. A custom model with lithium-ion ``param`` otherwise
    counts as lithium-ion, as pybamm's ``solve`` reads it for stoichiometry limits.
    """
    import pybamm

    return not (
        hasattr(type(model), "set_initial_state")
        or hasattr(model, "custom_set_initial_state")
    ) and (
        isinstance(
            model, pybamm.lithium_ion.BaseModel | pybamm.equivalent_circuit.Thevenin
        )
        or isinstance(getattr(model, "param", None), pybamm.LithiumIonParameters)
    )


def _builtin_family(model: pybamm.BaseModel) -> str | None:
    """The family a model's class is built into pybamm as, or None."""
    import pybamm

    cls = type(model)
    for family in _FAMILIES:
        if getattr(getattr(pybamm, family), cls.__name__, None) is cls:
            return family
    return None


def model_config(
    model: pybamm.BaseModel, structure: tuple | None = None
) -> dict[str, Any] | None:
    """Describe a built-in model by its class name, family and options.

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
        ``{"type": <class name>, "module": <family>, "options": {...}}``, or None
        when the model is not a built-in model of one of ``_FAMILIES`` or was
        edited after construction (variables, equations, conditions or events).
    """
    cls = type(model)
    family = _builtin_family(model)
    if family is None:
        return None
    defaults = _default_options(cls)
    if defaults is None:
        return None
    if structure is None:
        structure = model_structure(model)
    if structure != _fresh_structure(model):
        return None
    options = {
        key: _jsonable(value)
        for key, value in model.options.items()
        if value != defaults.get(key)
    }
    if options and not _takes_options(cls):
        return None
    return {"type": cls.__name__, "module": family, "options": options}


@functools.cache
def _default_options(cls: type[pybamm.BaseModel]) -> dict[str, Any] | None:
    """The options a class builds with when given none, or None if it cannot.

    Some built-in classes need an option to build at all:
    ``pybamm.lithium_ion.Basic3DThermalSPM`` raises without a ``"cell geometry"``.
    Such a model has no config to diff against the defaults, so it is sent whole.
    """
    try:
        return dict(cls().options)
    except Exception:
        return None


@functools.cache
def _takes_options(cls: type[pybamm.BaseModel]) -> bool:
    """Whether a class is built with ``options=``, as the server rebuilds a config.

    One that takes none is rebuilt only with its default options.
    """
    return "options" in inspect.signature(cls).parameters


#: Structure of an unedited built-in model, by class and options. Building a model
#: and walking its expression trees is slow, and a sweep asks for the same one per run.
_fresh_structures: dict[tuple, tuple | None] = {}


def _fresh_structure(model: pybamm.BaseModel) -> tuple | None:
    """Structure of a newly built model of ``model``'s class and options.

    None when the class cannot be rebuilt from those options alone, so nothing
    built from them can match the model.
    """
    cls = type(model)
    key = (cls, tuple(sorted((k, repr(v)) for k, v in model.options.items())))
    if key not in _fresh_structures:
        try:
            fresh = cls(options=dict(model.options)) if _takes_options(cls) else cls()
        except Exception:
            _fresh_structures[key] = None
        else:
            _fresh_structures[key] = model_structure(fresh)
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


def carrying_discretisation(
    model: pybamm.BaseModel, simulation: pybamm.Simulation
) -> pybamm.BaseModel:
    """A copy of a model sent whole, with the simulation's discretisation as defaults.

    A model the server rebuilds from a config gets its geometry from the class, so
    anything else is refused. A model sent whole carries its own discretisation
    (pybamm's ``Serialise`` writes ``default_geometry`` and the mesh defaults into the
    document), so the simulation's geometry, submeshes, spatial methods and mesh
    points travel with it. A subclass whose ``default_*`` is a property keeps it, and
    any difference is sent or refused as for any other model.

    Parameters
    ----------
    model : pybamm.BaseModel
        The model passed to the simulation; left unchanged.
    simulation : pybamm.Simulation
        The simulation whose discretisation the copy carries.

    Returns
    -------
    pybamm.BaseModel
        A shallow copy whose ``default_*`` are the simulation's.
    """
    carried = copy.copy(model)
    carried._default_geometry = simulation._geometry
    carried._default_submesh_types = dict(simulation._submesh_types)
    carried._default_spatial_methods = dict(simulation._spatial_methods)
    carried._default_var_pts = dict(simulation._var_pts)
    return carried


#: The only attributes of a mesh generator that pybamm's ``Serialise`` writes.
_SERIALISED_GENERATOR_ATTRIBUTES = frozenset({"submesh_type", "submesh_params"})


def check_serialisable_submeshes(simulation: pybamm.Simulation) -> None:
    """Refuse mesh generators that would reach the server without their settings.

    Only a model sent whole carries its mesh; a built-in one is rebuilt with its
    class's own generators.

    ``Serialise`` writes a generator as its submesh class and ``submesh_params``, so a
    subclass keeping more (``ScikitFemGenerator3D``'s geometry type and element size)
    would be rebuilt as a plain generator and fail, or mesh differently.

    Parameters
    ----------
    simulation : pybamm.Simulation
        The simulation to run, checked before anything of any run is uploaded.

    Raises
    ------
    NotImplementedError
        If its model is sent whole on a mesh generator whose settings ``Serialise``
        drops, such as the ``ScikitFemGenerator3D`` of ``Basic3DThermalSPM``.
    """
    lost = {
        domain: type(item).__name__
        for domain, item in simulation._submesh_types.items()
        if hasattr(item, "submesh_type") and not _serialised_whole(item)
    }
    if lost and model_config(simulation._unprocessed_model) is None:
        named = ", ".join(f"{name} on '{domain}'" for domain, name in lost.items())
        raise NotImplementedError(
            f"{_POC_LIMIT} meshes that pybamm's Serialise can send whole; this "
            f"simulation uses {named}, whose own settings it does not write, so the "
            "server cannot rebuild that mesh. 3D finite-element meshes, such as "
            "pybamm.lithium_ion.Basic3DThermalSPM's, are not supported yet. Run "
            "this model locally with ionworks.pybamm.configure(local=True)."
        )


def _serialised_whole(generator: Any) -> bool:
    """Whether ``Serialise`` writes everything a mesh generator holds.

    Reads ``__slots__`` as well as ``__dict__``: ``vars()`` alone would miss a slot,
    or raise for an object that has no ``__dict__``.
    """
    attributes = set(getattr(generator, "__dict__", {}))
    for cls in type(generator).__mro__:
        slots = getattr(cls, "__slots__", ())
        slots = (slots,) if isinstance(slots, str) else slots
        attributes.update(name for name in slots if hasattr(generator, name))
    return attributes <= _SERIALISED_GENERATOR_ATTRIBUTES


def discretisation_key(model: pybamm.BaseModel) -> str:
    """Fingerprint a model's default discretisation, as its document will carry it."""
    import pybamm

    serialise = pybamm.Serialise
    return json.dumps(
        {
            "geometry": _geometry_key(model.default_geometry),
            "var_pts": _var_pts(model.default_var_pts),
            "submesh_types": serialise.serialise_submesh_types(
                dict(model.default_submesh_types)
            )["submesh_types"],
            "spatial_methods": serialise.serialise_spatial_methods(
                dict(model.default_spatial_methods)
            )["spatial_methods"],
        },
        sort_keys=True,
        default=str,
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
    ``Temperature [°C]`` experiment parameter; a run that starts the cell elsewhere
    opens by moving the ambient (see ``_pybamm_ucp``). As in pybamm, an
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
        If a temperature is not a constant.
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
    return initial, ambient


def switches_ambient(
    parameter_values: pybamm.ParameterValues,
    experiment: pybamm.Experiment | None = None,
    model: pybamm.BaseModel | None = None,
) -> bool:
    """Whether the run's protocol moves the ambient temperature in a step of its own.

    It does when the cell starts away from the ambient, and around each step with a
    temperature of its own; those steps are not pybamm's.

    Parameters
    ----------
    parameter_values : pybamm.ParameterValues
        Parameter values, read for the temperatures.
    experiment : pybamm.Experiment, optional
        The simulation's experiment, if any.
    model : pybamm.BaseModel, optional
        The model, read for whether it uses the initial temperature at all.

    Returns
    -------
    bool
        True when ``protocol_text`` writes an ambient temperature step.
    """
    initial, ambient = temperatures(parameter_values, experiment, model)
    steps = experiment.steps if experiment is not None else []
    return initial != ambient or any(
        ucp.step_temperature(step, ambient) != ambient for step in steps
    )


def _reads_initial_temperature(model: pybamm.BaseModel) -> bool:
    """Whether a model's run depends on ``Initial temperature [K]``.

    An isothermal cell sits at the ambient temperature and never reads it, unless an
    electrode is composite, whose initial state splits the lithium between the phases
    at that temperature, or MSMR, whose initial concentrations are set from initial
    voltages at that temperature.
    """
    options = getattr(model, "options", None) or {}
    phases = options.get("particle phases", "1")
    return (
        options.get("thermal") != "isothermal"
        or options.get("open-circuit potential") == "MSMR"
        or any(p != "1" for p in (phases if isinstance(phases, tuple) else (phases,)))
    )


def protocol_text(
    experiment: pybamm.Experiment | None,
    t_eval: Sequence[float] | None,
    parameter_values: pybamm.ParameterValues,
    model: pybamm.BaseModel | None = None,
    *,
    t_interp: Sequence[float] | None = None,
) -> str:
    """Express what the simulation runs as a UCP protocol, in JSON.

    With an experiment, each cycle becomes a step block, so the server increments the
    cycle number where pybamm does, and a run of identical cycles is one block
    repeated. Without one, a plain ``solve(t_eval)`` becomes one step lasting until
    the last ``t_eval`` time, driven as the model's operating mode drives it.
    Either way the protocol keeps the model's own events as pybamm does, so a run
    stops at them as locally (see ``_pybamm_ucp.protocol_json``).

    Parameters
    ----------
    experiment : pybamm.Experiment or None
        The simulation's experiment, if any.
    t_eval : sequence of float or None
        Times passed to ``solve``; only the first and last are used.
    parameter_values : pybamm.ParameterValues
        Parameter values, read for what drives a plain solve, the temperatures and
        the cells in series.
    model : pybamm.BaseModel, optional
        The model, read for its operating mode, its variables, which custom steps and
        terminations are functions of, and whether it uses the initial temperature.
    t_interp : sequence of float, optional
        Times a plain solve records at, sent as its step's ``resolution.t_interp``.

    Returns
    -------
    str
        The UCP protocol as JSON (see ``_pybamm_ucp``).

    Raises
    ------
    ValueError
        If there is neither an experiment nor ``t_eval``.
    NotImplementedError
        If the current is neither constant nor a linear interpolant over time, the
        operating mode is CCCV or a function, or a step has no UCP equivalent.
    """
    # A model the server sets no SOC on starts from its parameter values.
    from_parameter_set = model is not None and not sets_soc(model)
    if experiment is not None:
        if t_interp is not None:
            raise NotImplementedError(
                f"{_POC_LIMIT} t_interp only without an experiment; set each "
                "step's period instead, e.g. '... (10 second period)'."
            )
        ucp.check_termination(experiment)
        initial, ambient = temperatures(parameter_values, experiment, model)
        cells = float(
            parameter_values.get(
                "Number of cells connected in series to make a battery", 1
            )
        )
        return ucp.protocol_json(
            ucp.experiment_protocol(
                experiment,
                ambient=ambient,
                initial=initial,
                cells_in_series=cells,
                variables=None if model is None else model.variables,
            ),
            experiment=True,
            from_parameter_set=from_parameter_set,
        )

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
    # An empty t_interp leaves pybamm's adaptive points, as no t_interp does.
    times = ucp.check_t_interp(t_interp, duration) if t_interp is not None else None
    times = times or None
    initial, ambient = temperatures(parameter_values, None, model)
    ramp_to = None if initial == ambient else ambient
    mode, control = _control_parameter(model)
    if mode != "current":
        value = _required(parameter_values, control)
        protocol = ucp.controlled_solve_protocol(
            model, mode, control, value, duration, ramp_to
        )
    else:
        current = _required(parameter_values, control)
        if times is not None and not isinstance(current, Number):
            # The engine stops at every point of the profile, which a local plain
            # solve does not, so the recorded points would differ.
            raise NotImplementedError(
                f"{_POC_LIMIT} t_interp only under a constant 'Current function "
                "[A]'. Use a pybamm.Experiment with pybamm.step.current(...) and a "
                "period instead."
            )
        protocol = ucp.plain_solve_protocol(current, duration, ramp_to=ramp_to)
    if times is not None:
        protocol = ucp.with_t_interp(protocol, times)
    return ucp.protocol_json(
        protocol, experiment=False, from_parameter_set=from_parameter_set
    )


#: The parameter each operating mode a plain solve runs under reads. CCCV and a
#: function of the model's variables have no UCP step that runs them as pybamm does.
_CONTROL_PARAMETERS = {
    "current": "Current function [A]",
    "voltage": "Voltage function [V]",
    "power": "Power function [W]",
    "differential power": "Power function [W]",
    "explicit power": "Power function [W]",
    "resistance": "Resistance function [Ohm]",
    "differential resistance": "Resistance function [Ohm]",
    "explicit resistance": "Resistance function [Ohm]",
}


def _control_parameter(model: pybamm.BaseModel | None) -> tuple[str, str]:
    """A plain solve's operating mode and the parameter it is driven by, or a
    refusal.
    """
    mode = (getattr(model, "options", None) or {}).get("operating mode", "current")
    if not isinstance(mode, str) or mode not in _CONTROL_PARAMETERS:
        raise NotImplementedError(
            f"{_POC_LIMIT} a solve without an experiment only under the "
            f"{', '.join(map(repr, _CONTROL_PARAMETERS))} operating modes; got "
            f"{mode!r}. Use a pybamm.Experiment, or run it locally with "
            "ionworks.pybamm.configure(local=True)."
        )
    return mode, _CONTROL_PARAMETERS[mode]


def _plain_step_name(value: float, mode: str, duration: float) -> str:
    """Name a plain solve under a constant current, power or voltage as one
    experiment step.
    """
    if mode == "voltage":
        return f"Hold at {value} V for {duration} seconds"
    if value == 0:
        return f"Rest for {duration} seconds"
    direction = "Discharge" if value > 0 else "Charge"
    unit = "A" if mode == "current" else "W"
    return f"{direction} at {abs(value)} {unit} for {duration} seconds"


#: Longest protocol name sent; longer ones end in an ellipsis.
_MAX_NAME = 100


def protocol_name(
    experiment: pybamm.Experiment | None,
    t_eval: Sequence[float] | None = None,
    parameter_values: pybamm.ParameterValues | None = None,
    model: pybamm.BaseModel | None = None,
) -> str:
    """Name a protocol after what it does, e.g. ``"Discharge at 1C …; Rest … × 100"``.

    Parameters
    ----------
    experiment : pybamm.Experiment or None
        The simulation's experiment, if any.
    t_eval : sequence of float, optional
        Times passed to a plain ``solve``, whose last one is its step's duration.
    parameter_values : pybamm.ParameterValues, optional
        A plain solve's parameter values, read for what drives it.
    model : pybamm.BaseModel, optional
        A plain solve's model, read for its operating mode.

    Returns
    -------
    str
        The first cycle's steps joined by ``"; "``, with ``× N`` when every cycle is
        that one, or the cycle count otherwise; a plain solve's one step; at most
        ``_MAX_NAME`` characters.
    """
    if experiment is None:
        mode, control = _control_parameter(model)
        value = _required(parameter_values, control)
        # Named after the step protocol_text sends.
        if (mode == "current" and isinstance(value, Number)) or ucp.holds_constant(
            model, mode, control, value
        ):
            name = _plain_step_name(float(value), mode, float(t_eval[-1]))
        elif mode == "current":
            name = "Current profile (pybamm)"
        else:
            name = f"{mode.capitalize()} control (pybamm)"
    else:
        lengths = list(experiment.cycle_lengths)
        steps = [
            ucp.profile_name(step)
            if ucp.is_profile_step(step)
            else step.description or str(step)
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


def at_voltage(
    model: pybamm.BaseModel,
    parameter_values: pybamm.ParameterValues,
    voltage: str,
    direction: str | None,
) -> pybamm.ParameterValues:
    """Return a copy of the parameter values whose initial state is at ``voltage``.

    An equivalent-circuit model's state is set by the model's family: parameter values
    loaded from a dict or JSON lose the tag pybamm reads it from, and would set a
    lithium-ion state.
    """
    import pybamm

    if isinstance(model, pybamm.equivalent_circuit.Thevenin):
        return pybamm.equivalent_circuit.set_initial_state(
            voltage, parameter_values, inplace=False
        )
    return parameter_values.set_initial_state(
        voltage, direction, model.param, False, model.options
    )


def parameter_set_soc(
    model: pybamm.BaseModel,
    parameter_values: pybamm.ParameterValues,
    *,
    voltage: str | None = None,
) -> float:
    """Return the SOC a local solve without ``initial_soc`` starts from.

    The server starts from an SOC. In a lithium-ion model the lithium in the working
    electrode of a half-cell, or the negative electrode otherwise, is linear in SOC,
    so the parameter set's amount fixes it; the concentrations that SOC sets must then
    match the parameter set's in every electrode phase. An equivalent-circuit model
    starts from its ``Initial SoC``.

    Parameters
    ----------
    model : pybamm.BaseModel
        The model to be solved, whose options decide the electrode SOH relation.
    parameter_values : pybamm.ParameterValues
        Parameter values without input parameters.
    voltage : str, optional
        The start voltage (e.g. ``"4.0 V"``) that set ``parameter_values``'s
        initial state, named in the error if that state is out of range.

    Returns
    -------
    float
        The initial state of charge, as a fraction between 0 and 1.

    Raises
    ------
    NotImplementedError
        If the model is neither lithium-ion nor equivalent-circuit, an
        equivalent-circuit ``Initial SoC`` is not a number from 0 to 1, the parameter
        set lacks what the electrode SOH calculation needs, the initial state lies
        outside 0 to 100% SOC, or no SOC reproduces it (e.g. the phases of a composite
        electrode are not in equilibrium, or an MSMR model's initial temperature
        differs from its reference temperature).
    """
    import pybamm

    advice = "Pass initial_soc to solve() to choose the start state."
    if isinstance(model, pybamm.equivalent_circuit.Thevenin):
        soc = parameter_values.get("Initial SoC")
        if not isinstance(soc, Number) or not 0 <= soc <= 1:
            raise NotImplementedError(
                f"{_POC_LIMIT} an equivalent-circuit model's 'Initial SoC' only as a "
                f"number between 0 and 1; got {soc!r}. {advice}"
            )
        return float(soc)
    if not isinstance(model, pybamm.lithium_ion.BaseModel):
        raise NotImplementedError(
            f"{_POC_LIMIT} starting from the parameter set's initial concentrations "
            f"only for lithium-ion models. {advice}"
        )
    param = model.param
    half_cell = model.options["working electrode"] == "positive"
    electrode = param.p if half_cell else param.n
    phases = [
        domain.phase_params[phase]
        for domain in ([param.p] if half_cell else [param.n, param.p])
        for phase in model.options.phases[domain.domain]
    ]

    def lithium(values: pybamm.ParameterValues) -> float:
        return float(values.evaluate(electrode.n_Li_init))

    def state_at(soc: float) -> pybamm.ParameterValues:
        return parameter_values.set_initial_state(
            soc, param=param, options=model.options, inplace=False
        )

    try:
        # Probed inside the range: pybamm's composite solve is inexact at 0% SOC.
        low, high = lithium(state_at(0.25)), lithium(state_at(0.75))
        soc = 0.25 + 0.5 * (lithium(parameter_values) - low) / (high - low)
        sent = state_at(min(max(soc, 0.0), 1.0))
        mismatched = [
            f"{phase.phase_prefactor}{phase.domain} electrode"
            for phase in phases
            if not math.isclose(
                sent.evaluate(phase.c_init_av),
                parameter_values.evaluate(phase.c_init_av),
                rel_tol=1e-4,
            )
        ]
    except (KeyError, ValueError, pybamm.SolverError) as exc:
        raise NotImplementedError(
            "Could not find the SOC of the parameter set's initial concentrations "
            f"({exc}). {advice}"
        ) from exc
    if not -1e-6 <= soc <= 1 + 1e-6:
        if voltage is None:
            start = f"The parameter set's initial concentrations are at {soc:.1%} SOC"
            fix = advice
        else:
            start = f"The start voltage initial_soc={voltage!r} is at {soc:.1%} SOC"
            fix = "Pass a voltage between the cell's voltages at 0% and 100% SOC."
        raise NotImplementedError(
            f"{start}, outside the 0-100% a remote solve can start from. {fix}"
        )
    soc = min(max(soc, 0.0), 1.0)
    if mismatched:
        raise NotImplementedError(
            "No initial SOC reproduces the parameter set's initial concentrations: "
            f"at {soc:.1%} SOC, pybamm sets a different initial state in the "
            f"{', '.join(mismatched)}. The phases of a composite electrode must be "
            "in equilibrium, and an MSMR model's initial temperature must equal its "
            f"reference temperature. {advice}"
        )
    return soc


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
    simulation: pybamm.Simulation,
    solver: pybamm.BaseSolver | None = None,
    model: pybamm.BaseModel | None = None,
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
    model : pybamm.BaseModel, optional
        The model whose defaults the settings differ from; the simulation's own by
        default, or the copy :func:`carrying_discretisation` returns.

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

    model = model if model is not None else simulation._model
    if _geometry_key(simulation._geometry) != _geometry_key(model.default_geometry):
        raise NotImplementedError(
            f"{_POC_LIMIT} a built-in model's default geometry, which the server "
            "builds from the model's class. A custom geometry runs with a model sent "
            "whole: build it as a pybamm.BaseModel."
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
