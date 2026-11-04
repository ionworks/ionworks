"""Shared type aliases for ``ionworks.pipeline`` field annotations."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Annotated, Any, Literal

import pandas as pd
import polars as pl
import pybamm
from pydantic import BeforeValidator, PlainValidator

from .data_loader import DataPayloadSpec, MetadataSpec, TimeSeriesSpec
from .serialize import serialize_parameters

#: Locator prefixes a string measurement must carry, saying where to read it from.
DATA_PREFIXES = ("file:", "folder:", "db:")


def _data():
    """Return ``ionworks.data`` if it has been imported, else ``None``.

    A loader only exists once ``ionworks.data`` is imported, so recognising one never
    needs to import it, and importing ``ionworks.pipeline`` stays independent of it.
    """
    return sys.modules.get(f"{__package__.rpartition('.')[0]}.data")


def is_data_loader(value: Any) -> bool:
    """Return whether ``value`` is an ``ionworks.data.DataLoader``."""
    data = _data()
    return data is not None and isinstance(value, data.DataLoader)


def _as_loader(value: Any) -> Any:
    data = _data()
    if data is not None and isinstance(value, (data.DataLoader, data.AnalysisLoader)):
        return value
    raise ValueError("expected an ionworks.data DataLoader or AnalysisLoader")


if TYPE_CHECKING:
    from ..data import AnalysisLoader, DataLoader

    _Loader = DataLoader | AnalysisLoader
else:
    _Loader = Annotated[object, PlainValidator(_as_loader)]


def _route_measurement_input(value: Any) -> Any:
    """Dispatch a dict payload to whichever named shape its keys identify.

    A plain column mapping is left alone: its keys are column names, so it
    cannot be validated against a closed set. ``time_series``, ``steps``,
    ``data``, ``options``, ``time_range``, ``analysis`` and ``metadata`` are
    therefore reserved — a column named one of these is read as a payload key.

    A string is checked for its locator prefix. The loader already requires one
    and rejects anything else, so this only moves that rejection to where the
    config is built.
    """
    if isinstance(value, str) and not value.startswith(DATA_PREFIXES):
        raise ValueError(
            f"A string measurement must start with one of "
            f"{', '.join(DATA_PREFIXES)} to say where to read it from; got "
            f"{value!r}. For a local file use 'file:{value}'."
        )
    if not isinstance(value, dict):
        return value
    keys = set(value)
    if "metadata" in keys and "data" in keys:
        return MetadataSpec.model_validate(value)
    if keys & {"time_series", "steps"}:
        return TimeSeriesSpec.model_validate(value)
    if keys & {"data", "options", "analysis"}:
        return DataPayloadSpec.model_validate(value)
    return value


NumberLike = int | float
"""Scalar real number (excludes ``bool`` and ``complex``)."""

NamedFloatMap = dict[str, float]
"""Map of variable name to ``float``."""

Electrode = Literal["positive", "negative"]
"""Electrode side enum used by half-cell objectives and models."""

ElectrodeOrLumped = Literal["positive", "negative", "lumped"]
"""``Electrode`` widened with ``"lumped"`` for OCP calculations that
combine both half-cells into a single curve."""

MeasurementInput = Annotated[
    str
    | pd.DataFrame
    | pl.DataFrame
    | _Loader
    | TimeSeriesSpec
    | DataPayloadSpec
    | MetadataSpec
    | dict[str, Any],
    BeforeValidator(_route_measurement_input),
]
"""Inputs accepted by data-driven objectives and calculations.

The parser dispatches on the runtime type:

- ``str``: a path-like spec (``"file:..."``, ``"folder:..."``, or
  ``"db:..."``).
- ``pandas.DataFrame`` / ``polars.DataFrame``: a tabular payload.
- ``ionworks.data.DataLoader``: pre-loaded experiment(s) with metadata.
- ``ionworks.data.AnalysisLoader``: one of a measurement's stored analyses,
  read as a feature table rather than a trace.
- ``dict``: routed by its keys to one of three named shapes —
  :class:`~ionworks.pipeline.data_loader.TimeSeriesSpec` (``time_series``,
  optionally ``steps``), :class:`~ionworks.pipeline.data_loader.DataPayloadSpec`
  (``data``, optionally ``options``), or
  :class:`~ionworks.pipeline.data_loader.MetadataSpec` (``data`` and
  ``metadata``) — each validated strictly, so a misspelt key or option is
  rejected at construction. A dict matching none of these is left open as a
  plain column mapping (its keys are column names, so they cannot be
  restricted to a closed set). Consequently ``time_series``, ``steps``,
  ``data``, ``options``, ``time_range``, ``analysis`` and ``metadata`` are
  reserved keys: a column literally named one of these is read as a payload
  key instead, not as a column.
"""

ParameterValuesLike = Annotated[
    dict[str, Any] | pybamm.ParameterValues, BeforeValidator(serialize_parameters)
]
"""A raw ``{name: value}`` mapping or a ``pybamm.ParameterValues``.

Serialised on the way in, so a plain dict and a ``pybamm.ParameterValues``
cannot diverge and the stored value is wire-native however it was assigned.
"""
