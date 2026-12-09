"""ionworks.pipeline — typed building blocks for Ionworks pipelines.

Describe a job by constructing schema objects (``iw.pipeline.Pipeline``,
``iw.pipeline.DataFit``, ``iw.pipeline.Parameter``,
``iw.pipeline.objectives.MSMRHalfCell``, …), then submit the top-level object's
``.to_config()`` through ``ionworks.api``. Bad field types and missing required
fields raise at construction, before anything reaches the server.
"""

import warnings

try:
    from importlib.metadata import version

    __version__ = version("ionworks")
except Exception:
    __version__ = "0.0.0"

from . import (
    base,
    calculations,
    core,
    costs,
    data_fit,
    direct_entries,
    distribution_samplers,
    library,
    models,
    objective_functions,
    objectives,
    parameter,
    parameter_estimators,
    plots,
    priors,
    results,
    stats,
    transforms,
    validation,
)

# Element-resolution registry — the stable, engine-facing surface for resolving
# a pipeline element config to its schema class (the engine parsers reuse these).
from ._element_registry import (
    LEGACY_ELEMENT_TYPE_ALIASES,
    canonicalize_element_type,
    entry_schema_for_name,
    schema_class_for,
    validate_element,
)

# Top-level schema entry points.
from .analysis import LinearConfidenceInterval, SobolSensitivity
from .base import BaseSchema, Pipeline
from .data_fit import ArrayDataFit, DataFit, DataFitOptions
from .data_loader import (
    AnalysisSpec,
    DataLoaderOptions,
    DataLoaderTransforms,
    DataPayloadSpec,
    TimeRangeSpec,
    MetadataSpec,
    TimeSeriesSpec,
)
from .examples import example_data, list_example_data
from .library import Library, Material
from .parameter import Parameter
from .results import (
    BaseResults,
    ConfidenceIntervalResult,
    EnsembleResult,
    OptimizationResult,
    ParameterEstimatorResult,
    PassthroughResult,
    PosteriorResult,
    RegressionResult,
    SensitivityResult,
    ValidationResult,
    from_config,
)
from .templates import Slot, has_slots, template_config
from .validation import Validation

# Alias so ``iws.optimizers`` is available as a top-level accessor.
optimizers = parameter_estimators


# Deprecated top-level names: use the submodule path instead (e.g. iws.objectives.MSMRHalfCell).
# Map name -> (submodule, submodule_path for message)
_TOP_LEVEL_DEPRECATED = {
    "MSMRHalfCell": (objectives, "objectives"),
    "MSMRFullCell": (objectives, "objectives"),
    "DirectEntry": (direct_entries, "direct_entries"),
}


#: Raised for ``iw.pipeline.SimplePipeline``, so code written against it learns what
#: replaced it rather than meeting a bare "no attribute".
_SIMPLE_PIPELINE_REMOVED = (
    "iw.pipeline.SimplePipeline was removed. Use iw.pipeline.Pipeline, which "
    "accepts the same elements, and submit it with client.pipeline. Migration guide: "
    "https://docs.ionworks.com/build/parameterize/api#migrating-to-pipeline"
)


def __getattr__(name: str):
    if name == "SimplePipeline":
        raise AttributeError(_SIMPLE_PIPELINE_REMOVED)
    if name in _TOP_LEVEL_DEPRECATED:
        submodule, submodule_path = _TOP_LEVEL_DEPRECATED[name]
        warnings.warn(
            f"Top-level access to {name!r} is deprecated and will be removed in a future version. "
            f"Use iw.pipeline.{submodule_path}.{name} instead.",
            category=DeprecationWarning,
            stacklevel=2,
        )
        return getattr(submodule, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ArrayDataFit",
    "BaseResults",
    "BaseSchema",
    "ConfidenceIntervalResult",
    "DataFit",
    "DataFitOptions",
    "AnalysisSpec",
    "DataLoaderOptions",
    "DataLoaderTransforms",
    "DataPayloadSpec",
    "TimeRangeSpec",
    "EnsembleResult",
    "LEGACY_ELEMENT_TYPE_ALIASES",
    "Library",
    "LinearConfidenceInterval",
    "Material",
    "MetadataSpec",
    "OptimizationResult",
    "Parameter",
    "ParameterEstimatorResult",
    "PassthroughResult",
    "Pipeline",
    "has_slots",
    "template_config",
    "PosteriorResult",
    "RegressionResult",
    "SensitivityResult",
    "Slot",
    "SobolSensitivity",
    "TimeSeriesSpec",
    "Validation",
    "ValidationResult",
    "base",
    "calculations",
    "canonicalize_element_type",
    "costs",
    "core",
    "data_fit",
    "direct_entries",
    "distribution_samplers",
    "entry_schema_for_name",
    "example_data",
    "from_config",
    "library",
    "list_example_data",
    "models",
    "objective_functions",
    "objectives",
    "optimizers",
    "parameter",
    "parameter_estimators",
    "plots",
    "priors",
    "results",
    "schema_class_for",
    "stats",
    "transforms",
    "validate_element",
    "validation",
]
