"""Slot markers that turn a pipeline into a fill-in template."""

from collections.abc import Callable
from contextvars import ContextVar
import copy
from dataclasses import KW_ONLY, dataclass, field
import math
import re
from typing import Annotated, Any, ClassVar, Literal
from uuid import uuid4

import pybamm
from pybamm.parameters.parameter_values import ParameterNameParser
import pydantic

from . import base
from .base import BaseSchema, _serialize_value
from .data_loader import DataLoaderOptions

# The token of the multiple measurement whose S.each fn is running, if any.
_EACH_SCOPE: ContextVar[str | None] = ContextVar("_EACH_SCOPE", default=None)


def _finite(v: Any) -> bool:
    """Whether ``v`` is a finite int or float (not a bool)."""
    return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v)


@dataclass(eq=False)
class Scalar:
    """A number the user fills in, usable anywhere a number goes.

    Without a ``default`` the user must enter a value. ``type`` is ``"number"`` or
    ``"integer"`` (whole numbers only, e.g. an iteration count). The slot's label
    defaults to the name it sits under, e.g. ``"<parameter> lower bound"``.

    Examples
    --------
    >>> iws.Parameter("x", initial_value=S.Scalar(1.0), bounds=(0, S.Scalar(2.0)))
    """

    default: float | int | None = None
    _: KW_ONLY
    type: Literal["number", "integer"] = "number"
    label: str | None = None
    help: str | None = None
    _id: str = field(default_factory=lambda: uuid4().hex, init=False, repr=False)
    _scope: str | None = field(default_factory=_EACH_SCOPE.get, init=False, repr=False)

    def __post_init__(self):
        if self.type not in ("number", "integer"):
            raise ValueError(
                f"Scalar type must be 'number' or 'integer'; got {self.type!r}"
            )
        if self.default is None:
            return
        if not _finite(self.default):
            raise ValueError(
                f"Scalar default must be a finite number; got {self.default!r}"
            )
        if self.type == "integer":
            if self.default != int(self.default):
                raise ValueError(
                    f"An integer Scalar needs a whole number default; got {self.default}"
                )
            self.default = int(self.default)

    def to_config(self) -> dict:
        """Serialize to a marker ``template_config`` turns into a slot."""
        return {"$scalar": vars(self).copy()}


@dataclass(eq=False)
class Measurement:
    """A measurement the user picks, used as an objective's ``data``.

    The slot key is a slug of ``label``. With ``multiple=True`` the user picks
    several, and the measurement is used through ``S.each``.

    Examples
    --------
    >>> iws.objectives.CurrentDriven(S.Measurement("GITT"), options=...)
    """

    label: str
    _: KW_ONLY
    #: Let the user pick a first and last step of the measurement. Turn it off for data
    #: with no steps to pick from.
    steps: bool = True
    multiple: bool = False
    #: Data options applied to every pick, e.g. ``{"first_step": 2}``: fields of
    #: ``DataLoaderOptions``, with step bounds as step indices.
    options: dict | None = None
    help: str | None = None
    _id: str = field(default_factory=lambda: uuid4().hex, init=False, repr=False)
    _repeated: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        if not _slug(self.label):
            raise ValueError(
                f"Measurement label needs a letter or digit; got {self.label!r}"
            )

    def to_config(self) -> dict:
        """Serialize to a marker ``template_config`` turns into a slot."""
        return {"$measurement": vars(self).copy()}

    @property
    def initial_voltage(self) -> "_DataValue":
        """The voltage the picked data starts at, read from it when the template runs.

        It is the start voltage of the first kept step, or the end voltage of the step
        before it when the steps are sliced. Use it as an objective's
        ``"Initial voltage [V]"``.

        Examples
        --------
        >>> gitt = S.Measurement("GITT pulses")
        >>> iws.objectives.CurrentDriven(
        ...     gitt, parameters={"Initial voltage [V]": gitt.initial_voltage}
        ... )
        """
        return _DataValue(self, "initial_voltage")

    @property
    def initial_temperature(self) -> "_DataValue":
        """The temperature the picked data starts at, in K, read when the template
        runs.

        It is the ``Temperature [degC]`` of the first sample of the first kept step,
        where ``initial_voltage`` is read, so a transform such as ``interpolate``
        that moves the first fitted sample does not move it; a ``DataLoader``'s own
        ``initial_temperature`` reads the transformed data instead. A measurement
        with no such column, or an empty first reading, fails the run. Use it as an
        objective's ``"Initial temperature [K]"`` and, for a test in a chamber held
        at that temperature, ``"Ambient temperature [K]"``.

        Examples
        --------
        >>> run = S.Measurement("C/2 discharge")
        >>> T0 = run.initial_temperature
        >>> iws.objectives.CurrentDriven(
        ...     run,
        ...     options={"model": "SPM"},
        ...     parameters={
        ...         "Initial temperature [K]": T0,
        ...         "Ambient temperature [K]": T0,
        ...     },
        ... )
        """
        return _DataValue(self, "initial_temperature")

    def initial_hysteresis_state(
        self, electrode: Literal["negative", "positive"]
    ) -> "_DataValue":
        """An electrode's hysteresis state at the start of the picked data.

        It follows the direction of the nearest earlier step that moved charge,
        skipping rests and EIS: after a charge the negative electrode starts at -1
        (lithiation branch) and the positive at 1 (delithiation branch), after a
        discharge the reverse, and both at 0 when nothing before the data moved
        charge. Use it as the ``"Initial hysteresis state in <electrode> electrode"``
        of each phase with a hysteresis open-circuit potential.

        Parameters
        ----------
        electrode : str
            ``"negative"`` or ``"positive"``.

        Examples
        --------
        >>> run = S.Measurement("C/2 discharge")
        >>> iws.objectives.CurrentDriven(
        ...     run,
        ...     options={"model": "SPM"},
        ...     parameters={
        ...         "Initial hysteresis state in negative electrode": (
        ...             run.initial_hysteresis_state("negative")
        ...         )
        ...     },
        ... )
        """
        return _hysteresis_value(self, electrode)


@dataclass(eq=False)
class _Pick:
    """A record the user picks; the slot key is a slug of ``label``."""

    _marker: ClassVar[str]
    label: str
    help: str | None = None
    _id: str = field(default_factory=lambda: uuid4().hex, init=False, repr=False)

    def __post_init__(self):
        if not _slug(self.label):
            raise ValueError(
                f"{type(self).__name__} label needs a letter or digit; got "
                f"{self.label!r}"
            )

    def to_config(self) -> dict:
        """Serialize to a marker ``template_config`` turns into a slot."""
        return {self._marker: vars(self).copy()}


class Model(_Pick):
    """A model the user picks: a model, or a parameterized model's model.

    It supplies the model only, never parameter values. The slot key is a slug of
    ``label``.

    Examples
    --------
    >>> iws.objectives.CurrentDriven(data, options={"model": S.Model("Cell model")})
    """

    _marker = "$model"


class Pipeline(_Pick):
    """A completed pipeline the user picks, used as a ``DirectEntry``'s ``pipeline_id``.

    The entry takes that pipeline's fitted parameter values. The slot key is a slug
    of ``label``.

    Examples
    --------
    >>> iws.direct_entries.DirectEntry(pipeline_id=S.Pipeline("Cathode half-cell fit"))
    """

    _marker = "$pipeline"


class CellSpec(_Pick):
    """A cell specification the user picks, used as a ``DirectEntry``'s ``cell_spec_id``.

    The entry reads its ``mapping``'s values from that specification. The slot key
    is a slug of ``label``.

    Examples
    --------
    >>> iws.direct_entries.DirectEntry(
    ...     cell_spec_id=S.CellSpec("Cell"),
    ...     mapping={"Negative electrode thickness [m]": "anode.thickness"},
    ... )
    """

    _marker = "$cell_spec"


class _Item:
    """One selected measurement of an ``S.each``."""

    def to_config(self) -> dict:
        """Serialize to the ``{"$slot": "$it"}`` wire form."""
        return {"$slot": "$it"}

    @property
    def initial_voltage(self) -> "_DataValue":
        """The voltage this measurement's data starts at, as ``Measurement``'s."""
        return _DataValue(self, "initial_voltage")

    @property
    def initial_temperature(self) -> "_DataValue":
        """The temperature this measurement's data starts at, in K, as
        ``Measurement``'s.
        """
        return _DataValue(self, "initial_temperature")

    def initial_hysteresis_state(
        self, electrode: Literal["negative", "positive"]
    ) -> "_DataValue":
        """An electrode's hysteresis state where this measurement's data starts, as
        ``Measurement``'s.
        """
        return _hysteresis_value(self, electrode)

    def parameter(self, name: str) -> "_ItemParameter":
        """This measurement's own copy of fitted parameter ``name``.

        Use it as a value in the objective's ``parameters``, and declare the
        parameter with ``S.per_item`` in the ``DataFit``'s ``parameters``. Each
        selected measurement then fits its own value, named as ``item_parameter_name``
        names it.

        Examples
        --------
        >>> h = "Total heat transfer coefficient [W.m-2.K-1]"
        >>> S.each(runs, lambda m: obj(m, parameters={h: m.parameter(h)}))
        """
        return _ItemParameter(name)


@dataclass(eq=False)
class _ItemParameter:
    """A reference to one item's copy of a per-item fitted parameter."""

    name: str
    _scope: str | None = field(default_factory=_EACH_SCOPE.get, init=False, repr=False)

    def to_config(self) -> dict:
        """Serialize to a ``$parameter`` marker naming the parameter."""
        return {"$parameter": self.name, "_scope": self._scope}


@dataclass(eq=False)
class _PerItem:
    """A fitted parameter declared once per selected measurement."""

    measurement: Measurement
    value: Any

    def to_config(self) -> dict:
        """Serialize to a ``$per_item`` marker ``template_config`` resolves."""
        return {
            "$per_item": self.measurement.to_config(),
            "value": _serialize_value(self.value),
        }


def item_parameter_name(name: str, item: str) -> str:
    """The name one item's copy of a per-item parameter is fitted under.

    The item's objective key goes before any trailing units, so
    ``"h [W.m-2.K-1]"`` for item ``"runs_2"`` is ``"h (runs_2) [W.m-2.K-1]"``.
    """
    base, sep, units = name.rpartition(" [")
    if sep and units.endswith("]"):
        return f"{base} ({item}) [{units}"
    return f"{name} ({item})"


#: Values a template can read from a measurement's data when it runs.
DATA_VALUES = (
    "initial_voltage",
    "initial_temperature",
    "initial_hysteresis_state_negative",
    "initial_hysteresis_state_positive",
)


def _hysteresis_value(source: "Measurement | _Item", electrode: str) -> "_DataValue":
    if electrode not in ("negative", "positive"):
        raise ValueError(
            f"electrode must be 'negative' or 'positive'; got {electrode!r}"
        )
    return _DataValue(source, f"initial_hysteresis_state_{electrode}")


@dataclass(eq=False)
class _DataValue:
    """A value read from a measurement's data when the template is rendered."""

    source: "Measurement | _Item"
    value: str

    def to_config(self) -> dict:
        """Serialize to a ``$data`` marker naming the measurement and the value."""
        return {"$data": self.source.to_config(), "value": self.value}


@dataclass(eq=False)
class _Each:
    """``value`` repeated once per selected measurement."""

    measurement: Measurement
    value: Any

    def to_config(self) -> dict:
        """Serialize to a ``$each`` marker ``template_config`` resolves."""
        return {
            "$each": self.measurement.to_config(),
            "value": _serialize_value(self.value),
        }


_MARKERS = (
    Scalar,
    Measurement,
    Model,
    Pipeline,
    CellSpec,
    _Item,
    _Each,
    _DataValue,
    _ItemParameter,
    _PerItem,
)


#: Element types that can't hold a marker.
_LEAF_TYPES = frozenset({int, float, bool, str, type(None)})


def _all_leaves(seq: list | tuple) -> bool:
    """Whether ``seq`` holds only plain values, checked without a Python-level loop.

    Inline data arrays run to millions of numbers, so walking them item by item
    would stall every pipeline submit.
    """
    return set(map(type, seq)) <= _LEAF_TYPES


def contains_slot(value: Any) -> bool:
    """Whether ``value`` is, or nests, a slot marker."""
    if isinstance(value, _MARKERS):
        return True
    if isinstance(value, dict):
        return any(contains_slot(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return not _all_leaves(value) and any(contains_slot(v) for v in value)
    return False


def _each(measurement: Measurement, fn: Callable[[Any], Any]) -> _Each:
    """Repeat ``fn``'s objective once per selected measurement.

    Parameters
    ----------
    measurement : Measurement
        A ``S.Measurement(..., multiple=True)``; the user picks any number of them.
    fn : callable
        Called once, with a placeholder for one selected measurement that goes
        wherever that measurement's data goes (e.g. an objective's ``data``). It
        returns the objective to repeat.

    Returns
    -------
    marker
        A marker used as a ``DataFit``'s ``objectives``. When the template runs it
        becomes one objective per selected measurement, keyed ``<slot key>_1``,
        ``<slot key>_2``, and so on.

    Notes
    -----
    Any ``S.Scalar`` created inside ``fn`` is per item: the user enters one value
    for each selected measurement, on that measurement's row of the form.
    ``S.Scalar``, ``S.Model``, ``S.Pipeline`` and ``S.CellSpec`` objects created
    outside ``fn`` are shared by every item. Using a per-item ``S.Scalar`` outside
    ``fn`` is an error, as is repeating one measurement in two ``S.each``.

    The placeholder reads its measurement's starting state from the data, as a
    ``Measurement`` does, and ``parameter(name)`` is its own copy of a fitted
    parameter declared with ``S.per_item``.

    Examples
    --------
    One EIS objective per selected spectrum, each starting at its data's voltage:

    >>> spectra = S.Measurement("EIS spectra", multiple=True)
    >>> fit = iws.DataFit(
    ...     objectives=S.each(
    ...         spectra,
    ...         lambda m: iws.objectives.EIS(
    ...             m,
    ...             options={"model": "SPM"},
    ...             parameters={"Initial voltage [V]": m.initial_voltage},
    ...         ),
    ...     ),
    ...     parameters=...,
    ... )
    """
    if not (isinstance(measurement, Measurement) and measurement.multiple):
        raise ValueError(
            f"S.each iterates a S.Measurement(..., multiple=True); got {measurement!r}"
        )
    if measurement._repeated:
        raise ValueError(
            f"Measurement '{measurement.label}' is already repeated by another "
            "S.each; declare a second S.Measurement"
        )
    reset = _EACH_SCOPE.set(measurement._id)
    try:
        value = fn(_Item())
    finally:
        _EACH_SCOPE.reset(reset)
    measurement._repeated = True
    return _Each(measurement, value)


def _per_item(measurement: Measurement, parameter: Any) -> _PerItem:
    """Fit ``parameter`` separately for each selected measurement.

    Parameters
    ----------
    measurement : Measurement
        The ``S.Measurement(..., multiple=True)`` an ``S.each`` repeats over.
    parameter : Parameter
        The fitted parameter, e.g. ``iws.Parameter(name, initial_value=...,
        bounds=...)``. Its ``S.Scalar`` slots, if any, are shared by every item.

    Returns
    -------
    marker
        A marker used as a value in a ``DataFit``'s ``parameters``, under the
        parameter's name. When the template runs it becomes one parameter per
        selected measurement, named by ``item_parameter_name``, which the item
        objectives reference through ``m.parameter(name)``.

    Notes
    -----
    Every per-item parameter declared must be referenced by the measurement's
    ``S.each`` objective, and every ``m.parameter(name)`` must be declared. An
    indexed name such as ``"X (1)"`` can't be fitted per item.

    Examples
    --------
    Fit one diffusivity across several discharges, with a heat transfer coefficient
    per discharge:

    >>> h = "Total heat transfer coefficient [W.m-2.K-1]"
    >>> runs = S.Measurement("Discharges", multiple=True)
    >>> fit = iws.DataFit(
    ...     objectives=S.each(
    ...         runs,
    ...         lambda m: iws.objectives.CurrentDriven(
    ...             m, options={"model": "SPMe"}, parameters={h: m.parameter(h)}
    ...         ),
    ...     ),
    ...     parameters={
    ...         D: iws.Parameter(D, initial_value=1e-14, bounds=(1e-15, 1e-13)),
    ...         h: S.per_item(runs, iws.Parameter(h, initial_value=10, bounds=(1, 100))),
    ...     },
    ... )
    """
    if not (isinstance(measurement, Measurement) and measurement.multiple):
        raise ValueError(
            "S.per_item fits per item of a S.Measurement(..., multiple=True); got "
            f"{measurement!r}"
        )
    return _PerItem(measurement, parameter)


class Slot:
    """Namespace for the markers that make a pipeline a template."""

    Scalar = Scalar
    Measurement = Measurement
    Model = Model
    Pipeline = Pipeline
    CellSpec = CellSpec
    each = staticmethod(_each)
    per_item = staticmethod(_per_item)


def _slug(label: str) -> str:
    """Lower-case ``label`` with each run of other characters replaced by ``_``."""
    return re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")


def _parameter_field(path: list) -> tuple[str, str] | None:
    """The (parameter name, field) of a scalar at ``path`` in a parameter, if any."""
    names = [p for p in path if isinstance(p, str)]
    if len(names) > 1 and path[-1] == "initial_value":
        return names[-2], "initial_value"
    if len(names) > 1 and len(path) > 1 and path[-2] == "bounds" and path[-1] in (0, 1):
        return names[-2], ("lower", "upper")[path[-1]]
    return None


def _label(path: list) -> str:
    """The name a scalar at ``path`` sits under, naming a parameter's field."""
    match _parameter_field(path):
        case (name, "initial_value"):
            return f"{name} initial value"
        case (name, bound):
            return f"{name} {bound} bound"
    field = next(p for p in reversed(path) if isinstance(p, str))
    # A prior sits under its parameter's name: priors/<name>/... or <name>/prior/...
    if "priors" in path:
        name = path[path.index("priors") + 1]
    elif "prior" in path:
        name = path[path.index("prior") - 1]
    else:
        return field
    return f"{name} prior {field}" if isinstance(name, str) and name != field else field


def _display(path: list) -> dict:
    """How the form groups a shared scalar: its pipeline element and parameter."""
    out = {}
    if len(path) > 1 and path[0] == "elements":
        out["group"] = path[1]
    if pf := _parameter_field(path):
        out["parameter"], out["field"] = pf
    return out


def _collect(pipeline: dict) -> tuple[dict, dict]:
    """Give each marker in a serialized pipeline a key; return (slots, pipeline)."""
    slots: dict[str, dict] = {}
    # Marker token -> key. A token, not id(), because an iws object may serialize
    # a copy of the marker.
    seen: dict[str, str] = {}

    def claim(node: dict, key: str, table: dict, path: list) -> str:
        [(marker, raw)] = node.items()
        if raw["_id"] in seen:
            return seen[raw["_id"]]
        if key in table:
            raise ValueError(
                f"Two different slots have the key '{key}'; give measurements, "
                "models, pipelines and cell specs distinct labels"
            )
        seen[raw["_id"]] = key
        spec = {"kind": marker[1:]}
        spec.update((k, v) for k, v in raw.items() if not k.startswith("_"))
        if marker == "$scalar":
            spec["label"] = raw["label"] or _label(path)
        table[key] = {k: v for k, v in spec.items() if v is not None}
        return key

    def walk(node, path: list, each: tuple[str, int, str] | None):
        if isinstance(node, list):
            return [walk(v, [*path, i], each) for i, v in enumerate(node)]
        if not isinstance(node, dict):
            return node
        if set(node) == {"$scalar"}:
            raw = node["$scalar"]
            # Created outside any S.each: shared, wherever it sits.
            if raw["_scope"] is None:
                key = claim(node, "/".join(map(str, path)), slots, path)
                slots[key] = {**_display(path), **slots[key]}
                return {"$slot": key}
            if each is None or raw["_scope"] != each[2]:
                where = (
                    "outside its S.each" if each is None else "in a different S.each"
                )
                raise ValueError(
                    f"An S.Scalar created inside an S.each is used {where} at "
                    f"'{'/'.join(map(str, path))}'; create it where it is used"
                )
            items = slots[each[0]].setdefault("item_slots", {})
            key = "/".join(map(str, path[each[1] :]))
            return {"$item": claim(node, key, items, path)}
        if set(node) in ({"$measurement"}, {"$model"}, {"$pipeline"}, {"$cell_spec"}):
            key = claim(node, _slug(next(iter(node.values()))["label"]), slots, path)
            if slots[key].get("multiple"):
                raise ValueError(
                    f"Measurement '{key}' takes several measurements; use it through "
                    "S.each"
                )
            return {"$slot": key}
        if "$data" in node:
            source = node["$data"]
            if "$measurement" not in source:
                if each is None:
                    raise ValueError(
                        "An S.each item's data value is used outside its S.each at "
                        f"'{'/'.join(map(str, path))}'"
                    )
                return {"$data": "$it", "value": node["value"]}
            key = claim(source, _slug(source["$measurement"]["label"]), slots, path)
            if slots[key].get("multiple"):
                raise ValueError(
                    f"Measurement '{key}' takes several measurements; read its data "
                    "values from the S.each item"
                )
            return {"$data": key, "value": node["value"]}
        if "$parameter" in node:
            if each is None or node["_scope"] != each[2]:
                raise ValueError(
                    f"m.parameter({node['$parameter']!r}) is used outside its S.each "
                    f"at '{'/'.join(map(str, path))}'"
                )
            return {"$parameter": node["$parameter"]}
        if "$per_item" in node:
            if each is not None:
                raise ValueError("S.per_item belongs in a DataFit's parameters")
            m = node["$per_item"]
            key = claim(m, _slug(m["$measurement"]["label"]), slots, path)
            # Path as if unwrapped, so its scalars are labelled by the parameter.
            return {"$per_item": key, "value": walk(node["value"], path, None)}
        if "$each" in node:
            if each is not None:
                raise ValueError("S.each cannot be nested inside another S.each")
            m = node["$each"]
            key = claim(m, _slug(m["$measurement"]["label"]), slots, path)
            scope = (key, len(path) + 1, m["$measurement"]["_id"])
            return {"$each": key, "value": walk(node["value"], [*path, "value"], scope)}
        return {k: walk(v, [*path, k], each) for k, v in node.items()}

    out = walk(pipeline, [], None)
    return slots, out


def template_config(
    pipeline: base.Pipeline, name: str | None = None, description: str | None = None
) -> dict:
    """Turn a pipeline holding ``S.*`` markers into a template config.

    The markers become ``slots`` (in order of first appearance), each replaced in the
    pipeline by a reference to its slot key.

    Parameters
    ----------
    pipeline : Pipeline
        The pipeline, with a marker wherever the user fills in a value.
    name : str, optional
        The template's name. Defaults to the pipeline's ``name``.
    description : str, optional
        What the template does. Defaults to the pipeline's ``description``.

    Returns
    -------
    dict
        ``{name, description, slots, pipeline}``.

    Raises
    ------
    TemplateFillError
        If the template has no name, the pipeline holds no markers (it is an
        ordinary pipeline to run as it is), or a marker is misplaced.

    Examples
    --------
    >>> template_config(iws.Pipeline(elements, name="GITT fit"))
    """
    name = name or pipeline.name
    if not name:
        raise TemplateFillError("A template needs a name: set the pipeline's name")
    config = pipeline.to_config()
    config.pop("name", None)
    config.pop("description", None)
    slots, config = _collect(config)
    if not slots:
        raise TemplateFillError(
            "The pipeline has no S.* slots, so there is nothing to fill in; run it "
            "as a pipeline instead"
        )
    out = {
        "name": name,
        "description": description or pipeline.description or "",
        "slots": slots,
        "pipeline": config,
    }
    out["slots"] = validate_template(out)
    return out


#: Keys of a marker before collection turns it into a slot reference.
_RAW_MARKER_KEYS = frozenset(
    {"$scalar", "$measurement", "$model", "$pipeline", "$cell_spec"}
)
#: Keys of a marker, before or after collection.
_MARKER_KEYS = _RAW_MARKER_KEYS | {
    "$each",
    "$slot",
    "$item",
    "$data",
    "$parameter",
    "$per_item",
}


def has_slots(value: Any) -> bool:
    """Whether ``value`` (a pipeline, or its config) still holds template slots."""
    if isinstance(value, _MARKERS):
        return True
    if isinstance(value, base.BaseSchema):
        value = value.to_config()
    if isinstance(value, dict):
        return bool(value.keys() & _MARKER_KEYS) or any(
            has_slots(v) for v in value.values()
        )
    if isinstance(value, (list, tuple)):
        return not _all_leaves(value) and any(has_slots(v) for v in value)
    return False


class TemplateFillError(ValueError):
    """A template, or a fill of it, is missing or invalid."""

    def __init__(self, message: str, slot: str | None = None):
        super().__init__(message)
        self.slot = slot


class _ScalarSpec(BaseSchema):
    _emit_type = False
    kind: Literal["scalar"]
    label: str
    help: str | None = None
    type: Literal["number", "integer"] = "number"
    default: pydantic.StrictInt | pydantic.StrictFloat | None = None
    #: The pipeline element the slot sits in, for grouping the form.
    group: str | None = None
    #: The parameter whose ``field`` the slot fills, when it sits in one.
    parameter: str | None = None
    field: Literal["initial_value", "lower", "upper"] | None = None

    @pydantic.model_validator(mode="after")
    def _check_default(self):
        d = self.default
        if d is not None and (
            not math.isfinite(d) or (self.type == "integer" and d != int(d))
        ):
            raise ValueError(f"default {d} is not a valid value for this slot")
        return self


def _is_index(v: Any) -> bool:
    return type(v) is int and v >= 0


def _step_defaults(options: dict) -> dict:
    """A measurement slot's options with its default step bounds in canonical form.

    A deprecated ``first_step_dict``/``last_step_dict`` naming a step becomes
    ``first_step``/``last_step``; one naming a cycle stays as it is.

    Raises
    ------
    ValueError
        If a bound is not a step index, ``{"step": n}`` or ``{"cycle": n}``, or both
        spellings of one bound are given. A string bound is a SQL query, which
        preview would run.
    """
    out = dict(options)
    for key in ("first_step", "last_step"):
        alias = f"{key}_dict"
        value, deprecated = out.get(key), out.get(alias)
        if value is not None and deprecated is not None:
            raise ValueError(f"Cannot specify both {key} and {alias}")
        if value is not None and not _is_index(value):
            raise ValueError(
                f"options['{key}'] must be a step index (a non-negative int); "
                f"got {value!r}"
            )
        if deprecated is None:
            continue
        if _is_index(deprecated):
            deprecated = {"step": deprecated}
        kind, n = (
            next(iter(deprecated.items()))
            if isinstance(deprecated, dict) and len(deprecated) == 1
            else (None, None)
        )
        if kind not in ("step", "cycle") or not _is_index(n):
            raise ValueError(
                f"options['{alias}'] must be {{'step': n}} or {{'cycle': n}} with n a "
                f"non-negative int; got {deprecated!r}"
            )
        if kind == "step":
            del out[alias]
            out[key] = n
    return out


class _MeasurementSpec(BaseSchema):
    _emit_type = False
    kind: Literal["measurement"]
    label: str
    help: str | None = None
    steps: bool = True
    multiple: bool = False
    options: dict | None = None
    item_slots: dict[str, _ScalarSpec] | None = None

    @pydantic.field_validator("options")
    @classmethod
    def _steps_are_indices(cls, options):
        if options is None:
            return None
        options = _step_defaults(options)
        # The rule the run applies, so an option it would reject fails on save.
        DataLoaderOptions.model_validate(options)
        return options

    @pydantic.model_validator(mode="after")
    def _items_need_multiple(self):
        if self.item_slots and not self.multiple:
            raise ValueError("only a multiple measurement slot has item_slots")
        return self


class _RecordSpec(BaseSchema):
    _emit_type = False
    kind: Literal["model", "pipeline", "cell_spec"]
    label: str
    help: str | None = None


_SPEC = pydantic.TypeAdapter(
    Annotated[
        _ScalarSpec | _MeasurementSpec | _RecordSpec,
        pydantic.Field(discriminator="kind"),
    ]
)


def validate_template(config: dict) -> dict[str, dict]:
    """Check a template config is well formed and its markers match its slots.

    Parameters
    ----------
    config : dict
        A ``template_config`` dict, or any dict with its ``slots`` and
        ``pipeline`` keys.

    Returns
    -------
    dict[str, dict]
        The slot specs in normalized form, which is what should be stored.

    Raises
    ------
    TemplateFillError
        If there are no slots, a slot spec is malformed, the pipeline has no
        ``elements`` mapping, a marker is malformed, unresolved, names an undeclared
        slot or one of the wrong kind, or sits in the wrong place relative to
        ``$each``, a declared slot is never referenced, a per-item parameter is
        declared outside a fit's parameters, referenced but not declared in its
        element, declared but not referenced, given a prior in the fit's ``priors``,
        or has an indexed name such as ``"X (1)"``.
    """
    slots, pipeline = config.get("slots"), config.get("pipeline")
    if not isinstance(slots, dict):
        raise TemplateFillError("Template slots must map each slot key to its spec")
    if not slots:
        raise TemplateFillError("A template needs at least one slot to fill in")
    if not isinstance(pipeline, dict) or not isinstance(pipeline.get("elements"), dict):
        raise TemplateFillError("Template pipeline must have an 'elements' mapping")
    specs = {}
    for key, spec in slots.items():
        try:
            specs[key] = _SPEC.validate_python(spec).to_config()
        except pydantic.ValidationError as e:
            raise TemplateFillError(f"Slot '{key}' is malformed: {e}", key) from None

    def spec_of(key: Any, marker: str) -> dict:
        if not isinstance(key, str):
            raise TemplateFillError(
                f"A {marker} marker must name a slot by its string key; got {key!r}"
            )
        if key not in specs:
            raise TemplateFillError(
                f"A {marker} marker references undeclared slot '{key}'; declared "
                f"slots are {sorted(specs)}",
                key,
            )
        used.add(key)
        return specs[key]

    used: set = set()
    # (element, slot, parameter name) of each per-item parameter declared, and
    # referenced.
    declared: set = set()
    referenced: set = set()

    def walk(node, each: str | None, path: tuple = ()):
        if isinstance(node, list):
            for i, v in enumerate(node):
                walk(v, each, (*path, i))
            return
        if not isinstance(node, dict):
            return
        if "$parameter" in node:
            ref = node["$parameter"]
            if set(node) != {"$parameter"} or not isinstance(ref, str):
                raise TemplateFillError(
                    f"A $parameter marker must be only a parameter name; got {node!r}"
                )
            if each is None:
                raise TemplateFillError(
                    f"{{'$parameter': {ref!r}}} must sit inside an $each value"
                )
            # An objective's parameters read "X (1)" as index 1 of an array X.
            indexed = [
                n
                for n in (path[-1] if path else None, ref)
                if isinstance(n, str) and ParameterNameParser.parse_indexed(n)
            ]
            if indexed:
                raise TemplateFillError(
                    f"Per-item parameter '{indexed[0]}' has an indexed name, which an "
                    "objective's parameters can't take; rename it without the "
                    "trailing '(<number>)'",
                    each,
                )
            referenced.add((path[1] if len(path) > 1 else None, each, ref))
            return
        if "$per_item" in node:
            key = node["$per_item"]
            spec = spec_of(key, "$per_item")
            if set(node) != {"$per_item", "value"} or not isinstance(
                node["value"], dict
            ):
                raise TemplateFillError(
                    f"$per_item over '{key}' needs exactly a parameter 'value'", key
                )
            if not spec.get("multiple"):
                raise TemplateFillError(
                    f"$per_item over '{key}', which must be a multiple measurement "
                    "slot",
                    key,
                )
            # Only a fit's parameters, at elements/<element>/parameters/<name>.
            in_fit = len(path) == 4 and path[::2] == ("elements", "parameters")
            element = pipeline["elements"].get(path[1]) if in_fit else None
            if not isinstance(element, dict) or element.get("element_type") not in (
                "data_fit",
                "array_data_fit",
            ):
                raise TemplateFillError(
                    f"$per_item over '{key}' must be a value in a fit's parameters",
                    key,
                )
            priors = element.get("priors")
            if isinstance(priors, dict) and path[3] in priors:
                raise TemplateFillError(
                    f"Per-item parameter '{path[3]}' has a prior in the fit's priors, "
                    "which would not reach its per-item copies; set the prior on the "
                    "parameter itself",
                    key,
                )
            declared.add((path[1], key, path[3]))
            walk(node["value"], None, (*path, "value"))
            return
        if len(node) > 1 and node.keys() & {"$slot", "$item"}:
            raise TemplateFillError(
                f"A slot reference must be the only key of its mapping; got "
                f"{sorted(node)}"
            )
        if set(node) == {"$slot"}:
            key = node["$slot"]
            if key == "$it":
                if each is None:
                    raise TemplateFillError(
                        "A {'$slot': '$it'} reference must sit inside an $each value",
                        key,
                    )
            elif spec_of(key, "$slot").get("multiple"):
                raise TemplateFillError(
                    f"Slot '{key}' takes several measurements; reference it through "
                    "$each",
                    key,
                )
            return
        if set(node) == {"$item"}:
            key = node["$item"]
            items = specs[each].get("item_slots") or {} if each else {}
            if not isinstance(key, str) or key not in items:
                raise TemplateFillError(
                    f"{{'$item': {key!r}}} is not a per-item slot of an enclosing "
                    "$each",
                    key if isinstance(key, str) else None,
                )
            used.add((each, key))
            return
        if "$data" in node:
            key, value = node["$data"], node.get("value")
            if set(node) != {"$data", "value"} or value not in DATA_VALUES:
                raise TemplateFillError(
                    f"A $data marker needs a 'value' of {list(DATA_VALUES)}; got "
                    f"{value!r}",
                    key if isinstance(key, str) else None,
                )
            if key == "$it":
                if each is None:
                    raise TemplateFillError(
                        "A {'$data': '$it'} marker must sit inside an $each value", key
                    )
                return
            spec = spec_of(key, "$data")
            if spec["kind"] != "measurement" or spec.get("multiple"):
                raise TemplateFillError(
                    f"$data reads slot '{key}', which must be a single measurement "
                    "slot",
                    key,
                )
            return
        if "$each" in node:
            key = node["$each"]
            if not spec_of(key, "$each").get("multiple"):
                raise TemplateFillError(
                    f"$each iterates slot '{key}', which must be a multiple "
                    "measurement slot",
                    key,
                )
            if each is not None:
                raise TemplateFillError(f"$each over '{key}' is nested in another", key)
            if set(node) != {"$each", "value"}:
                raise TemplateFillError(
                    f"$each over '{key}' needs exactly a 'value' to repeat per item",
                    key,
                )
            walk(node["value"], key, (*path, "value"))
            return
        if node.keys() & _RAW_MARKER_KEYS:
            raise TemplateFillError(
                "The pipeline holds an unresolved slot marker; build the template "
                "with template_config(pipeline)"
            )
        for k, v in node.items():
            walk(v, each, (*path, k))

    walk(pipeline, None)
    for element, key, name in referenced - declared:
        raise TemplateFillError(
            f"Per-item parameter '{name}' of '{key}' is used but not declared; add "
            f"it to the parameters of element '{element}' with S.per_item",
            key,
        )
    for element, key, name in declared - referenced:
        raise TemplateFillError(
            f"Per-item parameter '{name}' of '{key}' is declared but no '{key}' "
            f"objective of element '{element}' uses it",
            key,
        )
    for key, spec in specs.items():
        unused = [
            f"{key}/{k}" for k in spec.get("item_slots") or {} if (key, k) not in used
        ]
        if key not in used:
            unused.insert(0, key)
        if unused:
            raise TemplateFillError(
                f"Slot '{unused[0]}' is declared but nothing in the pipeline uses it",
                key,
            )
    return specs


def _number(key: str, name: str, spec: dict, v: Any) -> float | int:
    """Check a scalar fill, falling back to the default; return it as a number."""
    if v is None:
        v = spec.get("default")
    if v is None:
        raise TemplateFillError(f"{name} is required", key)
    if spec.get("type") == "integer":
        if isinstance(v, float) and v.is_integer():
            v = int(v)
        elif isinstance(v, str):
            try:
                v = int(v)
            except ValueError:
                pass
        if isinstance(v, bool) or not isinstance(v, int):
            raise TemplateFillError(f"{name} must be a whole number; got {v!r}", key)
        return v
    try:
        if isinstance(v, bool):
            raise TypeError
        v = float(v)
        if not math.isfinite(v):
            raise ValueError
    except (TypeError, ValueError):
        raise TemplateFillError(f"{name} must be a number; got {v!r}", key) from None
    return v


_MEASUREMENT_KEYS = ("measurement_id", "first_step", "last_step")
#: The fill key(s) each record slot kind takes its id under.
_ID_KEYS = {
    "model": ("model_id", "parameterized_model_id"),
    "pipeline": ("pipeline_id",),
    "cell_spec": ("cell_spec_id",),
}


def _step(key: str, name: str, fill: dict, k: str) -> int | None:
    """The fill's ``k`` step index as a non-negative int, or None if unset."""
    v = fill.get(k)
    if v is None:
        return None
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        raise TemplateFillError(
            f"{name} {k} must be a non-negative whole number; got {v!r}", key
        )
    return v


def _measurement(key: str, name: str, spec: dict, v: Any) -> dict:
    """Check one measurement fill; return it normalized, item scalars included."""
    if (
        not isinstance(v, dict)
        or not isinstance(v.get("measurement_id"), str)
        or not v["measurement_id"]
    ):
        raise TemplateFillError(f"{name} needs a measurement", key)
    items = spec.get("item_slots") or {}
    extra = sorted(set(v) - {*_MEASUREMENT_KEYS, *items})
    if extra:
        raise TemplateFillError(
            f"{name} fill has unknown keys {extra}; it takes "
            f"{[*_MEASUREMENT_KEYS, *items]}",
            key,
        )
    first, last = (_step(key, name, v, k) for k in ("first_step", "last_step"))
    if not spec.get("steps") and (first is not None or last is not None):
        raise TemplateFillError(f"{name} doesn't take a step range", key)
    if first is not None and last is not None and first > last:
        raise TemplateFillError(
            f"{name} first_step ({first}) must not be after last_step ({last})", key
        )
    out = {
        "measurement_id": v["measurement_id"],
        "first_step": first,
        "last_step": last,
    }
    for k, s in items.items():
        out[k] = _number(key, f"{name} '{s['label']}'", s, v.get(k))
    return out


def validate_fills(slots: dict[str, dict], fills: dict) -> dict:
    """Apply defaults and check each fill against its slot spec.

    Parameters
    ----------
    slots : dict
        Mapping of slot key to spec, as returned by ``validate_template``.
    fills : dict
        Mapping of slot key to the user's value: a number for a scalar slot;
        ``{measurement_id, first_step?, last_step?}`` for a measurement slot (a list
        of them, each also holding its per-item scalars, for a multiple one); and
        ``{model_id}`` or ``{parameterized_model_id}`` for a model slot;
        ``{pipeline_id}`` for a pipeline slot; and ``{cell_spec_id}`` for a cell
        spec slot.

    Returns
    -------
    dict
        The fills with defaults applied, scalars as ``float`` (``int`` when
        ``type`` is ``"integer"``) and measurement step indices as ``int``.

    Raises
    ------
    TemplateFillError
        If a fill names an undeclared slot, a slot with no default has no fill, or a
        fill is malformed for its kind.
    """
    unknown = sorted(set(fills) - set(slots))
    if unknown:
        raise TemplateFillError(
            f"Fills name slots this template doesn't have: {unknown}; its slots are "
            f"{sorted(slots)}",
            unknown[0],
        )
    out = {}
    for key, spec in slots.items():
        v, name, kind = fills.get(key), f"'{spec['label']}'", spec["kind"]
        if kind == "scalar":
            out[key] = _number(key, name, spec, v)
        elif kind in _ID_KEYS:
            ids = _ID_KEYS[kind]
            id_ = next(iter(v.values()), None) if isinstance(v, dict) else None
            if not (
                isinstance(id_, str) and id_ and len(v) == 1 and set(v) <= set(ids)
            ):
                need = " or ".join(ids)
                need = f"exactly one of {need}" if len(ids) > 1 else f"a {need}"
                raise TemplateFillError(f"{name} needs {need}; got {v!r}", key)
            out[key] = v
        elif not spec.get("multiple"):
            out[key] = _measurement(key, name, spec, v)
        elif v is None or v == []:
            raise TemplateFillError(f"{name} is required", key)
        elif not isinstance(v, list):
            raise TemplateFillError(
                f"{name} needs a list of measurements; got {v!r}", key
            )
        else:
            out[key] = [
                _measurement(key, f"{name} item {i + 1}", spec, item)
                for i, item in enumerate(v)
            ]
    return out


def _item_keys(key: str, fill: list) -> list[str]:
    """The objective key of each item of a multiple measurement slot's fill."""
    return [f"{key}_{i + 1}" for i in range(len(fill))]


def _render_measurement(key: str, spec: dict, fill: dict) -> dict:
    """Render one measurement fill to its ``{"data", "options"}`` wire form."""
    try:
        # A template stored before its options were checked on save.
        opts = _step_defaults(spec.get("options") or {})
    except ValueError as e:
        raise TemplateFillError(f"'{spec['label']}': {e}", key) from None
    for k in ("first_step", "last_step"):
        if fill.get(k) is not None:
            opts[k] = fill[k]
            opts.pop(f"{k}_dict", None)
    payload = {"data": f"db:{fill['measurement_id']}"}
    if opts:
        payload["options"] = opts
    return payload


def substitute(
    pipeline: dict,
    slots: dict[str, dict],
    fills: dict,
    model: Callable[[dict], dict] | None = None,
    data_value: Callable[[dict, str, str], float | None] | None = None,
) -> dict:
    """Replace every slot marker in a template's pipeline with its rendered fill.

    Parameters
    ----------
    pipeline : dict
        A template's ``pipeline`` config, holding ``$slot``/``$each``/``$item``
        markers. A ``$per_item`` parameter becomes one parameter per selected
        measurement, and each item's ``$parameter`` reference that item's copy, both
        named by ``item_parameter_name``.
    slots : dict
        Mapping of slot key to spec, as in the template's ``slots``.
    fills : dict
        Validated fills, as returned by ``validate_fills``.
    model : callable, optional
        Resolves a model slot's fill (``{model_id}`` or ``{parameterized_model_id}``)
        to the model config placed where the marker is (for a parameterized model,
        its model's config). It is called once per model slot and raises
        ``ValueError`` with the reason when the fill can't be resolved.
    data_value : callable, optional
        Reads a value (one of ``DATA_VALUES``) from a measurement, given the
        measurement's rendered ``{"data", "options"}``, the value's name and the key
        of the slot reading it. It returns None, or raises ``ValueError`` with the
        reason, when the data has no such value.

    Returns
    -------
    dict
        The pipeline with every marker replaced.

    Raises
    ------
    TemplateFillError
        If a marker names a slot the template doesn't declare or that has no fill,
        a model or data value has no resolver or fails to resolve, or a per-item
        parameter's rendered name is already taken.
    """
    models: dict[str, dict] = {}

    def get(key: str) -> tuple[dict, Any]:
        spec = slots.get(key)
        if spec is None:
            raise TemplateFillError(
                f"Template references an undefined slot '{key}'", key
            )
        if key not in fills:
            raise TemplateFillError(f"'{spec['label']}' was not filled", key)
        return spec, fills[key]

    def resolve_model(key: str, spec: dict, fill: dict) -> dict:
        if key not in models:
            if model is None:
                raise TemplateFillError(
                    f"'{spec['label']}': no model resolver was given", key
                )
            try:
                models[key] = model(fill)
            except ValueError as e:
                raise TemplateFillError(f"'{spec['label']}': {e}", key) from None
        return copy.deepcopy(models[key])

    def read(key: str, label: str, measurement: dict, value: str) -> float:
        name = f"'{label}' {value.replace('_', ' ')}"
        if data_value is None:
            raise TemplateFillError(f"{name}: no data value resolver was given", key)
        try:
            v = data_value(measurement, value, key)
        except ValueError as e:
            raise TemplateFillError(f"{name}: {e}", key) from None
        if v is None:
            raise TemplateFillError(f"{name} could not be read from its data", key)
        return v

    def walk(node, it=None, it_spec=None, it_key=None, it_tag=None):
        if isinstance(node, list):
            return [walk(v, it, it_spec, it_key, it_tag) for v in node]
        if not isinstance(node, dict):
            return node
        if "$parameter" in node:
            name = item_parameter_name(node["$parameter"], it_tag)
            return _serialize_value(pybamm.Parameter(name))
        if set(node) == {"$slot"}:
            key = node["$slot"]
            if key == "$it":
                return _render_measurement(it_key, it_spec, it)
            spec, fill = get(key)
            if spec["kind"] == "measurement":
                return _render_measurement(key, spec, fill)
            if spec["kind"] == "model":
                return resolve_model(key, spec, fill)
            if spec["kind"] in ("pipeline", "cell_spec"):
                return fill[f"{spec['kind']}_id"]
            return fill
        if set(node) == {"$item"}:
            return it[node["$item"]]
        if "$data" in node:
            key = node["$data"]
            if key == "$it":
                rendered = _render_measurement(it_key, it_spec, it)
                return read(it_key, it_spec["label"], rendered, node["value"])
            spec, fill = get(key)
            rendered = _render_measurement(key, spec, fill)
            return read(key, spec["label"], rendered, node["value"])
        if "$each" in node:
            key = node["$each"]
            spec, fill = get(key)
            return {
                tag: walk(node["value"], item, spec, key, tag)
                for tag, item in zip(_item_keys(key, fill), fill, strict=True)
            }
        out = {}
        for k, v in node.items():
            if not (isinstance(v, dict) and "$per_item" in v):
                out[k] = walk(v, it, it_spec, it_key, it_tag)
                continue
            slot = v["$per_item"]
            _, fill = get(slot)
            for tag in _item_keys(slot, fill):
                name = item_parameter_name(k, tag)
                if name in node or name in out:
                    raise TemplateFillError(
                        f"Two parameters are both named '{name}'; rename one of them",
                        slot,
                    )
                out[name] = walk(v["value"])
        return out

    return walk(pipeline)
