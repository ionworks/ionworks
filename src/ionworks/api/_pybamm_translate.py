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

#: The pybamm model families Ionworks runs; the server rebuilds their built-in models.
_FAMILIES = ("lithium_ion", "equivalent_circuit")
_FAMILY_PREFIX = "pybamm.models.full_battery_models."


def check_model_family(
    model: pybamm.BaseModel, experiment: pybamm.Experiment | None = None
) -> None:
    """Refuse a model from a pybamm chemistry family Ionworks does not run yet.

    A subclass is refused when any class it builds on belongs to such a family, as
    ``pybamm.sodium_ion.BasicDFN`` does although it extends the lithium-ion base.

    An equivalent-circuit model runs only unedited, rebuilt on the server from its
    options; pybamm cannot yet reload one sent whole. It runs only without an
    experiment: the protocol engine does not stop a step at the model's 0% or 100%
    SoC, so a step that reaches one would run on outside the model's range.

    Parameters
    ----------
    model : pybamm.BaseModel
        The model passed to the simulation.
    experiment : pybamm.Experiment, optional
        The simulation's experiment, if any.

    Raises
    ------
    NotImplementedError
        If the model is, for example, a ``pybamm.lead_acid`` or
        ``pybamm.sodium_ion`` model, or an equivalent-circuit model subclassed,
        edited after construction or run with an experiment.
    """
    import pybamm

    if isinstance(model, pybamm.equivalent_circuit.Thevenin) and experiment is not None:
        raise NotImplementedError(
            f"{_POC_LIMIT} equivalent-circuit models only in a solve without an "
            "experiment: a step would not stop at the model's 0% or 100% SoC, and "
            "would run on past it with wrong results. Solve with t_eval and a "
            "'Current function [A]', or run it locally with "
            "ionworks.pybamm.configure(local=True)."
        )
    if isinstance(model, pybamm.equivalent_circuit.Thevenin) and (
        model_config(model) is None
    ):
        raise NotImplementedError(
            f"{_POC_LIMIT} equivalent-circuit models only as a built-in "
            "pybamm.equivalent_circuit.Thevenin, with any options; this one is a "
            "subclass or was edited after construction (variables, equations, "
            "conditions or events). Run it locally with "
            "ionworks.pybamm.configure(local=True)."
        )
    for cls in type(model).__mro__:
        if not cls.__module__.startswith(_FAMILY_PREFIX):
            continue
        family = cls.__module__.removeprefix(_FAMILY_PREFIX).split(".")[0]
        if family not in ("base_battery_model", *_FAMILIES):
            raise NotImplementedError(
                f"{type(model).__name__} is a pybamm.{family} model, and only "
                "lithium-ion and equivalent-circuit models run on Ionworks for now. "
                "Run this one locally with ionworks.pybamm.configure(local=True)."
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
        when the model is not a built-in ``pybamm.lithium_ion`` or
        ``pybamm.equivalent_circuit`` model or was edited after construction
        (variables, equations, conditions or events).
    """
    cls = type(model)
    family = _builtin_family(model)
    if family is None:
        return None
    defaults = _default_options(cls)
    if defaults is None or not _takes_options(cls):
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

    ``BasicDFN``, ``BasicSPM`` and a few other classes take none, so are sent whole.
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


#: The cut-off parameter a custom model's voltage-limit event compares against, and
#: the direction of step it stops.
_CUTOFFS = {
    "discharge": "Lower voltage cut-off [V]",
    "charge": "Upper voltage cut-off [V]",
}


def validate_model_events(model: pybamm.BaseModel) -> None:
    """Refuse events the protocol runner would silently discard.

    Built-in model events are handled by the protocol engine. A custom model class may
    have voltage cut-off events, which are written into the protocol's steps (see
    :func:`step_cutoffs`); any other custom event cannot be preserved by that engine. A
    model with no events (``model.events = []``) gets no stop conditions.
    """
    events = sorted(
        (event.name, event.expression.id, event.event_type.value)
        for event in model.events
    )
    if _events_as_built(model):
        supported = not events or events == _fresh_structure(model)[-1]
    else:
        supported = len(_cutoff_directions(model)) == len(model.events)
    if not supported:
        raise NotImplementedError(
            f"{_POC_LIMIT} unchanged built-in model events, no events at all "
            "(model.events = []), or custom models whose only events are voltage "
            "cut-offs ('Voltage [V]' minus 'Lower voltage cut-off [V]', or 'Upper "
            "voltage cut-off [V]' minus 'Voltage [V]'). The protocol runner cannot "
            "preserve other model events; express stop conditions in a "
            "pybamm.Experiment instead."
        )


def _events_as_built(model: pybamm.BaseModel) -> bool:
    """Whether a model's events are judged against its class's own, as built.

    A built-in class that cannot be rebuilt from the model's options has nothing to
    compare against, so its events are read as a custom model's are.
    """
    return _builtin_family(model) is not None and _fresh_structure(model) is not None


def _cutoff_shapes(model: pybamm.BaseModel) -> dict[int, str]:
    """A voltage cut-off event's expression id, and the step direction it stops."""
    import pybamm

    voltage = model.variables.get("Voltage [V]")
    if voltage is None:
        return {}
    low = pybamm.Parameter(_CUTOFFS["discharge"])
    high = pybamm.Parameter(_CUTOFFS["charge"])
    return {(voltage - low).id: "discharge", (high - voltage).id: "charge"}


def _cutoff_directions(model: pybamm.BaseModel) -> list[str]:
    """The step direction each of a custom model's voltage cut-off events stops."""
    import pybamm

    shapes = _cutoff_shapes(model)
    return [
        shapes[event.expression.id]
        for event in model.events
        if event.event_type == pybamm.EventType.TERMINATION
        and event.expression.id in shapes
    ]


def step_cutoffs(
    model: pybamm.BaseModel, parameter_values: pybamm.ParameterValues
) -> dict[str, float] | None:
    """Voltage limits a custom model's own events would stop its steps at.

    The protocol runner replaces model events with its own, so these are written into
    each step instead, as a local solve would stop there.

    Parameters
    ----------
    model : pybamm.BaseModel
        The model passed to the simulation.
    parameter_values : pybamm.ParameterValues
        The run's parameter values, holding the cut-offs.

    Returns
    -------
    dict[str, float] or None
        The cut-off for ``"discharge"`` and/or ``"charge"`` steps, empty for a model
        with no cut-off events (including ``model.events = []``); None for a built-in
        model with its own events, which stops at the parameter set's cut-offs as those
        events do.
    """
    if model.events and _events_as_built(model):
        return None
    return {
        direction: float(_required(parameter_values, _CUTOFFS[direction]))
        for direction in dict.fromkeys(_cutoff_directions(model))
    }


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


def dropped_events(model: pybamm.BaseModel) -> list[str]:
    """Name the model's stop events a run on Ionworks does not stop at.

    The protocol runner ends each step on the step's own ends, so a model's other
    termination events (electrode porosity, interface utilisation, crack length, an
    ECM's surface SoC limits, ...) do not end the run.

    Parameters
    ----------
    model : pybamm.BaseModel
        The model to be solved.

    Returns
    -------
    list[str]
        The names of the termination events, other than the voltage cut-offs.
    """
    import pybamm

    cutoffs = _cutoff_shapes(model)
    # An equivalent-circuit model runs only plain solves, which end at its 0% and
    # 100% SoC (see ``_soc_stop``).
    soc = isinstance(model, pybamm.equivalent_circuit.Thevenin)
    return [
        event.name
        for event in model.events
        if event.event_type == pybamm.EventType.TERMINATION
        and event.expression.id not in cutoffs
        and not (soc and event.name in ("Minimum SoC", "Maximum SoC"))
    ]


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
    cutoffs: Mapping[str, float] | None = None,
    *,
    t_interp: Sequence[float] | None = None,
    initial_soc: float | None = None,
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
    cutoffs : Mapping[str, float], optional
        A custom model's voltage cut-offs (:func:`step_cutoffs`): written into every
        ``"discharge"`` / ``"charge"`` step with no voltage end of its own, and the
        only ones a plain solve stops at. None, for a built-in model, ends a plain
        solve at the parameter set's cut-offs and leaves experiment steps as written.
    t_interp : sequence of float, optional
        Times a plain solve records at, sent as its step's ``resolution.t_interp``.
    initial_soc : float, optional
        The SOC the run starts from, read for an equivalent-circuit model's plain
        solve; defaults to the parameter set's.

    Returns
    -------
    str
        Experiment text: a list of cycle tuples (runs of identical ones as
        ``[(...)] * N``), or a single step for a plain solve. A run with what text
        cannot carry (a profile, termination, scheduled step, step temperature,
        cells in series, a cell starting away from the ambient, or ``t_interp``)
        gets UCP JSON instead (see ``_pybamm_ucp``).

    Raises
    ------
    ValueError
        If there is neither an experiment nor ``t_eval``.
    NotImplementedError
        If the current is neither constant nor a linear interpolant over time, or a
        step has no UCP equivalent.
    """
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
        # The server's text parser compares voltage cut-offs with the cell voltage,
        # where pybamm compares them with the battery's.
        if ucp.needs_protocol(experiment, ambient) or initial != ambient or cells != 1:
            return ucp.protocol_json(
                ucp.experiment_protocol(
                    experiment,
                    ambient=ambient,
                    initial=initial,
                    cells_in_series=cells,
                    cutoffs=cutoffs,
                )
            )
        lines = []
        for step in experiment.steps:
            description = step.description
            if '"' in description:
                raise NotImplementedError(
                    f"{_POC_LIMIT} experiment steps written as text without "
                    f"quotes; got {step!r}."
                )
            lines.append(f'"{_with_cutoff(step, description, cutoffs)}"')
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
    # An empty t_interp leaves pybamm's adaptive points, as no t_interp does.
    times = ucp.check_t_interp(t_interp, duration) if t_interp is not None else None
    times = times or None
    mode = (getattr(model, "options", None) or {}).get("operating mode", "current")
    if mode != "current":
        # The step drives the current, which the model would not read.
        raise NotImplementedError(
            f"{_POC_LIMIT} a solve without an experiment only under the 'current' "
            f"operating mode; got {mode!r}. Run it locally with "
            "ionworks.pybamm.configure(local=True)."
        )
    initial, ambient = temperatures(parameter_values, None, model)
    current = _required(parameter_values, "Current function [A]")
    if isinstance(model, _thevenin()):
        if initial_soc is None:
            initial_soc = parameter_set_soc(model, parameter_values)
        duration = _soc_stop(current, duration, parameter_values, initial_soc)
        if times is not None:
            times = [time for time in times if time <= duration]
    limits = _plain_cutoffs(parameter_values, cutoffs)
    if times is not None and not isinstance(current, Number):
        # The engine stops at every point of the profile, which a local plain
        # solve does not, so the recorded points would differ.
        raise NotImplementedError(
            f"{_POC_LIMIT} t_interp only under a constant 'Current function "
            "[A]'. Use a pybamm.Experiment with pybamm.step.current(...) and a "
            "period instead."
        )
    if isinstance(current, Number) and initial == ambient and times is None:
        return _plain_step_text(float(current), duration, limits)
    protocol = ucp.plain_solve_protocol(
        current,
        duration,
        limits["discharge"],
        limits["charge"],
        ramp_to=None if initial == ambient else ambient,
    )
    if times is not None:
        protocol = ucp.with_t_interp(protocol, times)
    return ucp.protocol_json(protocol)


def _plain_cutoffs(
    parameter_values: pybamm.ParameterValues,
    cutoffs: Mapping[str, float] | None,
) -> dict[str, float | None]:
    """The voltage cut-off a plain solve stops at in each direction, if any.

    The server's protocol engine does not apply the model's voltage-limit events, so
    the cut-off a local solve would stop at is written into the step: the parameter
    set's for a built-in model, the model's own cut-off events for a custom one.
    """
    if cutoffs is None:
        return {
            direction: _required(parameter_values, name)
            for direction, name in _CUTOFFS.items()
        }
    return {direction: cutoffs.get(direction) for direction in _CUTOFFS}


def _plain_step_text(
    current: float, duration: float, cutoffs: Mapping[str, float | None]
) -> str:
    """A plain solve under a constant current as one experiment step."""
    if current == 0:
        return f"Rest for {duration} seconds"
    direction = "discharge" if current > 0 else "charge"
    text = f"{direction.capitalize()} at {abs(current)} A for {duration} seconds"
    limit = cutoffs[direction]
    return text if limit is None else f"{text} or until {limit} V"


def _thevenin() -> type:
    import pybamm

    return pybamm.equivalent_circuit.Thevenin


def _soc_stop(
    current: Any,
    duration: float,
    parameter_values: pybamm.ParameterValues,
    initial_soc: float,
) -> float:
    """When an equivalent-circuit model's 0% or 100% SoC event ends a plain solve.

    The protocol engine drops model events, so the step lasts until then instead. Its
    SoC counts the charge the current passes, and a plain solve fixes the current in
    advance, so that time is known before the run.

    Parameters
    ----------
    current : float or pybamm.Interpolant
        ``Current function [A]``: a constant, or a linear interpolant over time.
    duration : float
        The last ``t_eval`` time, in seconds.
    parameter_values : pybamm.ParameterValues
        Parameter values holding ``Cell capacity [A.h]``.
    initial_soc : float
        The SoC the run starts from, as a fraction.

    Returns
    -------
    float
        The time the SoC first reaches 0 or 1, or ``duration`` if it does not.

    Raises
    ------
    NotImplementedError
        If the cell capacity is not a constant.
    ValueError
        If the run starts at an SoC limit and moves past it, which pybamm refuses.
    """
    import numpy as np

    capacity = _required(parameter_values, "Cell capacity [A.h]")
    if not isinstance(capacity, Number):
        raise NotImplementedError(
            f"{_POC_LIMIT} a constant 'Cell capacity [A.h]' for an equivalent-circuit "
            f"model's plain solve; got {type(capacity).__name__}."
        )
    if isinstance(current, Number):
        t, i = np.array([0.0, duration]), np.full(2, float(current))
    else:
        t = np.asarray(current.x[0], dtype=float)
        i = np.asarray(current.y, dtype=float).ravel()
        keep = t < duration
        t, i = (
            np.append(t[keep], duration),
            np.append(i[keep], np.interp(duration, t, i)),
        )
    # The charge passed, in A.s, at which the SoC reaches 0 (discharging, current
    # positive) or 1 (charging).
    limits = (
        (initial_soc * capacity * 3600, 1),
        ((initial_soc - 1) * capacity * 3600, -1),
    )
    passed = 0.0
    for t0, t1, i0, i1 in zip(t[:-1], t[1:], i[:-1], i[1:], strict=True):
        slope = (i1 - i0) / (t1 - t0)
        # Within a segment the charge passed is passed + i0 s + slope s^2 / 2.
        hits = [
            root.real
            for limit, sign in limits
            for root in np.roots([slope / 2, i0, passed - limit])
            if abs(root.imag) < 1e-12
            and 0 <= root.real <= t1 - t0
            and sign * (i0 + slope * root.real) > 0
        ]
        if hits:
            stop = float(t0 + min(hits))
            if stop == 0:
                raise ValueError(
                    f"The run starts at {initial_soc:.0%} SoC and the current moves it "
                    "past that limit at once, which pybamm refuses too."
                )
            return stop
        passed += (i0 + i1) / 2 * (t1 - t0)
    return duration


#: Longest protocol name sent; longer ones end in an ellipsis.
_MAX_NAME = 100


def _with_cutoff(
    step: Any, description: str, cutoffs: Mapping[str, float] | None
) -> str:
    """``description``, ending at its direction's cut-off unless it ends on voltage."""
    cutoff = (cutoffs or {}).get(getattr(step, "direction", None) or "")
    if cutoff is None or any(
        type(end).__name__ == "VoltageTermination" for end in step.termination or []
    ):
        return description
    return f"{description} or until {cutoff} V"


def protocol_name(
    experiment: pybamm.Experiment | None,
    t_eval: Sequence[float] | None = None,
    parameter_values: pybamm.ParameterValues | None = None,
    cutoffs: Mapping[str, float] | None = None,
) -> str:
    """Name a protocol after what it does, e.g. ``"Discharge at 1C …; Rest … × 100"``.

    Parameters
    ----------
    experiment : pybamm.Experiment or None
        The simulation's experiment, if any.
    t_eval : sequence of float, optional
        Times passed to a plain ``solve``, whose last one is its step's duration.
    parameter_values : pybamm.ParameterValues, optional
        A plain solve's parameter values, read for its current.
    cutoffs : mapping, optional
        A custom model's cut-offs, from :func:`step_cutoffs`.

    Returns
    -------
    str
        The first cycle's steps joined by ``"; "``, with ``× N`` when every cycle is
        that one, or the cycle count otherwise; a plain solve's one step; at most
        ``_MAX_NAME`` characters.
    """
    if experiment is None:
        current = _required(parameter_values, "Current function [A]")
        if isinstance(current, Number):
            name = _plain_step_text(
                float(current),
                float(t_eval[-1]),
                _plain_cutoffs(parameter_values, cutoffs),
            )
        else:
            name = "Current profile (pybamm)"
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
