"""
Simulation client for running battery simulations.

This module provides the :class:`SimulationClient` for running battery
simulations using the Universal Cycler Protocol (UCP) format. It supports
single simulations, batch simulations with design of experiments (DOE),
and PyBaMM-based modeling.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
import io
import time
from typing import Annotated, Any, Literal, cast

import polars as pl
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from ._dataframe import parquet_to_dataframe
from ._project_id import resolve_project_id
from ._simulation_columns import (
    ensure_steps_delta_columns,
    ensure_time_series_capacity_columns,
)
from ._simulation_settings import normalize_simulation_settings
from .errors import IonworksError, _job_failed_error
from .job import JobResponse
from .models import PaginatedList, _build_endpoint, _parse_list_response
from .pybamm_solution import RemoteSolution
from .validators import DataFrame


@dataclass(eq=False)
class SimulationResult:
    """Typed result returned by :meth:`SimulationClient.get_result`."""

    #: Time-series data with one row per time point. Column names follow the
    #: platform convention (e.g. ``"Time [s]"``, ``"Voltage [V]"``). Returns
    #: a polars DataFrame by default; a pandas DataFrame when
    #: ``set_dataframe_backend("pandas")`` is active.
    time_series: DataFrame
    #: Step-level summary with one row per protocol step. Returns the same
    #: DataFrame type as ``time_series``.
    steps: DataFrame
    #: Scalar metrics computed over the full simulation (e.g. cycle-level
    #: summaries). Not tabular; returned as a plain dict.
    metrics: dict[str, Any]


class QuickModelConfig(BaseModel):
    """Quick model configuration for protocol-based simulations.

    A quick model builds a system ECM from a nominal capacity and a chemistry
    name — it does not take a base ``model_id`` (that is what a full
    parameterized model is for).
    """

    capacity: float = Field(default=1.0, description="Cell capacity in Ah")
    chemistry: str = Field(default="NMC/Graphite", description="Chemistry name")


#: Keys the backend accepts inside a quick-model config. Used to recognise a
#: flat quick-model dict passed as ``parameterized_model`` and re-nest it under
#: the ``"quick_model"`` key the batch endpoint expects.
_QUICK_MODEL_KEYS = ("capacity", "chemistry", "resistance_pct", "cell_spec_id")

#: The server's ``JobStatus.ACTIVE_STATUSES``.
_RUNNING_STATUSES = frozenset({"pending", "processing", "waiting"})

#: Simulation record fields that point at stored results: the storage folder, the
#: newer layout's storage prefix, or results kept inline on runs that predate both.
_RESULT_FIELDS = ("storage_folder", "storage_prefix", "simulation_data")


def _has_results(record: dict[str, Any]) -> bool:
    """Whether a simulation record points at stored results."""
    return any(record.get(field) for field in _RESULT_FIELDS)


def _ending(job: JobResponse) -> str:
    """How a failed or canceled job ended, to follow its simulation's id."""
    if job.status == "canceled" and not job.error:
        return "was canceled"
    return f"{job.status}: {job.error or 'unknown error'}"


def _normalize_parameterized_model(parameterized_model: Any) -> Any:
    """Normalise a ``parameterized_model`` value into a backend-accepted shape.

    The batch endpoint recognises a quick model only when its fields are nested
    under a ``"quick_model"`` key. Users (and the QuickModelConfig helper)
    naturally pass a *flat* ``{"capacity": ..., "chemistry": ...}`` dict, which
    would otherwise fall through to full-model resolution and fail. This wraps
    such a flat dict so quick models work as documented. A full model dict
    (has ``model_id``/``parameters``), an already-nested ``{"quick_model": ...}``
    dict, or a model-id string passes through unchanged.

    Parameters
    ----------
    parameterized_model : Any
        A quick-model dict, ``QuickModelConfig``, full model dict, or model-id
        string.

    Returns
    -------
    Any
        The same value, with a flat quick-model dict re-nested under
        ``"quick_model"``.
    """
    if isinstance(parameterized_model, QuickModelConfig):
        return {"quick_model": parameterized_model.model_dump()}
    if isinstance(parameterized_model, dict):
        pm = parameterized_model
        is_flat_quick_model = (
            "quick_model" not in pm
            and "model_id" not in pm
            and "parameters" not in pm
            and any(k in pm for k in _QUICK_MODEL_KEYS)
        )
        if is_flat_quick_model:
            return {"quick_model": {k: pm[k] for k in _QUICK_MODEL_KEYS if k in pm}}
    return parameterized_model


class _StrictModel(BaseModel):
    """Base for request configs: a misspelt or misplaced key raises.

    Otherwise it would be dropped silently, running a simulation without the
    setting the caller asked for.
    """

    model_config = ConfigDict(extra="forbid")


class ProtocolExperimentConfig(_StrictModel):
    """Protocol experiment configuration."""

    protocol: str = Field(description="YAML protocol string (UCP format)")
    name: str = Field(description="Protocol name for template naming")


class DOERow(_StrictModel):
    """Design of experiments row configuration."""

    type: str = Field(description="Type: 'range', 'discrete', or 'normal'")
    name: str = Field(description="Parameter name")
    # For range type
    min: float | None = Field(default=None, description="Minimum value")
    max: float | None = Field(default=None, description="Maximum value")
    count: int | None = Field(
        default=None, description="Number of samples (for grid/random)"
    )
    # For discrete type
    values: list[float] | None = Field(default=None, description="Discrete values")
    # For normal type
    mean: float | None = Field(default=None, description="Mean value")
    std: float | None = Field(default=None, description="Standard deviation")


def _check_bounds(bounds: tuple[float, float] | None) -> tuple[float, float] | None:
    if bounds is not None and not bounds[0] < bounds[1]:
        raise ValueError(
            f"bounds must be (lower, upper) with lower < upper; got {bounds}"
        )
    return bounds


class LimitConstraint(_StrictModel):
    """A bound a variable must stay within over the whole run."""

    variable: str = Field(description="Model variable, e.g. 'Voltage [V]'.")
    min: float | None = Field(
        default=None,
        description="The variable's minimum over the run must be at least this.",
    )
    max: float | None = Field(
        default=None,
        description="The variable's maximum over the run must be at most this.",
    )

    @model_validator(mode="after")
    def _has_a_bound(self) -> LimitConstraint:
        if self.min is None and self.max is None:
            raise ValueError(f"Constraint on {self.variable!r} needs a min or a max.")
        return self


class LimitObjective(_StrictModel):
    """What an operating limit optimizes: one statistic of a variable over the run."""

    action: Literal["Maximize", "Minimize"] = Field(
        description="Maximize or minimize the statistic."
    )
    variable: str = Field(description="Model variable, e.g. 'Time [s]'.")
    metric: Literal["First", "Last", "Minimum", "Maximum", "Mean"] = Field(
        default="Last", description="Statistic of the variable over the run."
    )


class OperatingLimitSpec(_StrictModel):
    """The value of one protocol input that optimizes an objective under constraints."""

    kind: Literal["operating_limit"] = "operating_limit"
    input: str = Field(
        description='Protocol input searched, read as input["<name>"], e.g. '
        "'Cruise time [s]'. Any value given for it in the experiment is ignored."
    )
    bounds: tuple[float, float] = Field(description="(lower, upper) range searched.")
    objective: LimitObjective = Field(
        description="What the limit optimizes, e.g. maximize the last 'Time [s]' "
        "for the longest mission."
    )
    constraints: list[LimitConstraint] = Field(
        min_length=1, description="Bounds the run must stay within."
    )
    tolerance: float = Field(
        default=1e-4, gt=0, description="Bracket width, as a fraction of the bounds."
    )
    name: str | None = Field(
        default=None,
        description="Metric name of the limit; defaults to the input's name.",
    )

    _bounds_ordered = field_validator("bounds")(_check_bounds)


class PeakPowerSpec(_StrictModel):
    """The highest constant power the protocol's input["Power [W]"] pulse holds."""

    kind: Literal["peak_power"] = "peak_power"
    voltage_limit: float | None = Field(
        default=None,
        description="Voltage the run may not reach [V]; defaults to the protocol's "
        "own safety limit, else the model's lower cut-off for discharge and upper "
        "cut-off for charge.",
    )
    direction: Literal["Discharge", "Charge"] = Field(
        default="Discharge", description="Peak discharge power, or peak charge power."
    )
    bounds: tuple[float, float] | None = Field(
        default=None,
        description="Power range searched [W]; defaults to 1/100 to 100 times the "
        "cell's 1C power.",
    )
    tolerance: float = Field(
        default=1e-5, gt=0, description="Bracket width, as a fraction of the bounds."
    )

    _bounds_ordered = field_validator("bounds")(_check_bounds)


#: An operating-limit search, selected by ``kind``.
OperatingLimitConfig = Annotated[
    OperatingLimitSpec | PeakPowerSpec, Field(discriminator="kind")
]


class DesignParametersDOE(_StrictModel):
    """Design of experiments configuration."""

    sampling: str = Field(
        description="Sampling strategy: 'grid', 'random', or 'latin_hypercube'"
    )
    rows: list[DOERow] = Field(description="DOE row configurations")
    count: int | None = Field(
        default=None, description="Total count for non-grid sampling"
    )


class ParameterTable(_StrictModel):
    """A function-valued parameter given as a lookup table, interpolated in ``x``.

    Replaces a function with an interpolant in the function's first input, the
    others ignored: a table of electrolyte conductivity against concentration
    replaces a function of concentration and temperature.
    """

    x: list[float] = Field(description="Input values, strictly increasing.")
    y: list[float] = Field(description="Parameter value at each x.")
    interpolator: Literal["linear", "cubic", "pchip"] = Field(
        default="linear", description="How values between table points are found."
    )

    @model_validator(mode="after")
    def _check_points(self) -> ParameterTable:
        if len(self.x) != len(self.y):
            raise ValueError(
                f"x has {len(self.x)} values but y has {len(self.y)}; give one y per x."
            )
        if len(self.x) < 2:
            raise ValueError("A table needs at least two points.")
        if any(b <= a for a, b in zip(self.x, self.x[1:], strict=False)):
            raise ValueError("x must be strictly increasing.")
        return self


#: A design-parameter override: a number, or a table for a function-valued one.
DesignParameterValue = float | str | ParameterTable


class SimulationCondition(_StrictModel):
    """The inputs of one simulation in an explicit list of runs."""

    experiment_parameters: dict[str, float | str] = Field(
        default_factory=dict,
        description=(
            "Values for the protocol's inputs in this run, e.g. "
            "{'Temperature [°C]': 25}. Override the request's shared "
            "experiment_parameters. 'Initial hysteresis state' sets the cell's "
            "hysteresis history, from -1 (after a discharge) through 0 (average) "
            "to 1 (after a charge); it is rejected for a model without hysteresis."
        ),
    )
    design_parameters: dict[str, DesignParameterValue] = Field(
        default_factory=dict,
        description=(
            "Model-parameter overrides for this run. A function-valued "
            "parameter takes a table {'x': [...], 'y': [...]}."
        ),
    )


class ProtocolSimulationBatchRequest(_StrictModel):
    """Request model for batch protocol-based simulation."""

    parameterized_model: Any = Field(
        description=(
            "Model can be: a quick-model dict {'capacity': <Ah>, 'chemistry': "
            "<name>} (builds a system ECM; no base model_id), a QuickModelConfig, "
            "a full model dict {'model_id': ..., 'parameters': {...}}, or a "
            "parameterized-model ID string."
        )
    )
    protocol_experiment: ProtocolExperimentConfig | None = Field(
        default=None,
        description=(
            "Protocol experiment configuration (UCP YAML plus a name). Provide "
            "exactly one of this or ``protocol_id``."
        ),
    )
    protocol_id: str | None = Field(
        default=None,
        description=(
            "Id of a saved protocol to run. Provide exactly one of this or "
            "``protocol_experiment``."
        ),
    )
    design_parameters_doe: DesignParametersDOE | None = Field(
        default=None,
        description="Design of experiments configuration. Omit for a single simulation.",
    )
    conditions: list[SimulationCondition] | None = Field(
        default=None,
        description=(
            "Explicit list of runs, one simulation per entry, each with its own "
            "experiment and design parameters. Use in place of "
            "``design_parameters_doe`` when the runs are not a sampled design."
        ),
    )
    experiment_parameters: dict[str, float | str] | None = Field(
        default=None,
        description=(
            "Experiment parameters for any inputs in the protocol, plus an "
            "optional 'Initial hysteresis state' for a model with hysteresis, from "
            "-1 (after a discharge) to 1 (after a charge). With ``conditions``, a shared default each condition can "
            "override."
        ),
    )
    max_backward_jumps: int | None = Field(
        default=None,
        description=(
            "Maximum backward jumps allowed (for goto statements). Defaults "
            "to 1000 when unset."
        ),
    )
    study_id: str | None = Field(default=None, description="Optional study UUID")
    project_id: str | None = Field(
        default=None,
        description=(
            "Project the protocol belongs to. Required by the backend for "
            "``protocol_experiment``: the parsed protocol is created as a "
            "project-scoped experiment template. Falls back to the project_id "
            "configured on the Ionworks client (or IONWORKS_PROJECT_ID) when "
            "omitted. With ``protocol_id`` it is optional, and the saved "
            "protocol's own project is used when it is omitted."
        ),
    )
    extra_variables: list[str] | None = Field(
        default=None,
        description=(
            "Optional list of extra model variables to include in simulation "
            "output (e.g., ['Anode potential [V]', 'Cathode potential [V]']). "
            "A name the model does not carry is refused when the simulation is "
            "submitted. If provided, these override any extra variables "
            "defined in the experiment template."
        ),
    )
    outputs_only: bool | None = Field(
        default=None,
        description=(
            "Keep only the simulation's output variables (the default time "
            "series, ``extra_variables`` and what the protocol's metrics read) "
            "instead of the solver's full state. Much smaller for large models and "
            "long runs, but a variable not kept cannot be read afterwards."
        ),
    )
    keep_partial_on_solver_error: bool | None = Field(
        default=None,
        description=(
            "When a step's solver fails after an earlier step has solved, keep the "
            "steps that solved and complete the run, with the error in its "
            "'Solver error' metric, as pybamm's experiment solve does, instead of "
            "failing it. A failure in the first step still fails the run."
        ),
    )
    simulation_settings: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Numerics for these runs: any of 'solver', 'var_pts', 'submesh_types' "
            "and 'spatial_methods', in pybamm's serialized form (e.g. "
            "{'solver': {'type': 'IDAKLUSolver', 'rtol': 1e-6}, "
            "'var_pts': {'x_n': 30}}), plus 'discretisation_kwargs' (any of "
            "'check_model', 'remove_independent_variables_from_rhs' and "
            "'resolve_coupled_variables', each a bool). Overrides the "
            "parameterized model's own settings key by key, for these runs only; "
            "mesh maps merge per domain and a solver or discretisation_kwargs "
            "replaces the model's whole. Runs that differ only in these settings "
            "are distinct simulations. Solver and mesh classes are limited to an "
            "allowlist the backend enforces."
        ),
    )

    operating_limit: OperatingLimitConfig | None = Field(
        default=None,
        description=(
            "Run the protocol at the limit of one of its inputs instead of at a "
            "given value, found by bisection; the limit is reported in the "
            "simulation's metrics. A PeakPowerSpec (or {'kind': 'peak_power', ...}) "
            'for the highest power the steps with value input["Power [W]"] hold '
            "for their full duration before the voltage limit ends the run, or an "
            "OperatingLimitSpec (or {'kind': 'operating_limit', ...}) for the value "
            "of any input optimizing an objective while every constrained variable "
            "stays within its min/max over the run. A value given for the searched "
            "input in experiment_parameters is ignored."
        ),
    )
    force_rerun: bool = Field(
        default=False,
        description=(
            "Solve again even when an identical run already exists in the project, "
            "restarting that simulation in place (same id) instead of reusing its "
            "result."
        ),
    )

    @model_validator(mode="after")
    def _exactly_one_protocol_source(self) -> ProtocolSimulationBatchRequest:
        if (self.protocol_experiment is None) == (self.protocol_id is None):
            raise ValueError(
                "Provide exactly one of 'protocol_experiment' (UCP YAML) or "
                "'protocol_id' (a saved protocol)."
            )
        return self

    @model_validator(mode="after")
    def _at_most_one_run_list(self) -> ProtocolSimulationBatchRequest:
        if self.conditions is not None and self.design_parameters_doe is not None:
            raise ValueError(
                "Provide either 'conditions' (an explicit list of runs) or "
                "'design_parameters_doe' (a sampled design), not both."
            )
        if self.conditions is not None and not self.conditions:
            raise ValueError("'conditions' must contain at least one run.")
        return self


class SimulationResponse(BaseModel):
    """Response model for simulation creation."""

    simulation_id: str = Field(description="Simulation UUID")
    job_id: str = Field(description="Job UUID")
    protocol_id: str | None = Field(
        default=None,
        description="The saved protocol the simulation ran. For an inline "
        "protocol this is the protocol it resolved to: an existing one with the "
        "same content in the project, or a newly saved one.",
    )
    already_existed: bool = Field(
        default=False,
        description="True when an identical run (same model, protocol inputs, "
        "design and options) already existed, finished or still running, and "
        "was returned instead of starting a new one.",
    )


def _operating_limit_payload(
    spec: OperatingLimitSpec | PeakPowerSpec | None,
) -> dict[str, Any] | None:
    """The fields the caller set, plus ``kind``, so the backend applies its own
    defaults and a run dedups against one that sent the same dict."""
    if spec is None:
        return None
    return {"kind": spec.kind, **spec.model_dump(mode="json", exclude_unset=True)}


def _has_table(design_parameters: dict[str, Any]) -> bool:
    """Whether any override is a table (a ``ParameterTable`` or its dict form)."""
    return any(
        isinstance(value, ParameterTable | dict) for value in design_parameters.values()
    )


def _design_parameters_to_single_row_doe(
    design_parameters: dict[str, float],
) -> DesignParametersDOE:
    """Translate a flat ``design_parameters`` mapping to a one-row discrete DOE.

    Each entry becomes a ``discrete`` :class:`DOERow` with a single-element
    ``values`` list, wrapped in a ``grid`` :class:`DesignParametersDOE` — the
    canonical single-simulation shape consumed by ``protocol_batch``.
    """
    return DesignParametersDOE(
        sampling="grid",
        rows=[
            DOERow(type="discrete", name=name, values=[float(value)])
            for name, value in design_parameters.items()
        ],
    )


def expected_doe_simulation_count(doe: DesignParametersDOE) -> int:
    """Return the number of simulations a DOE will produce.

    For ``grid`` sampling, this is the product of the per-row sample counts
    (``len(values)`` for discrete rows, ``count`` for range rows). For
    ``random`` and ``latin_hypercube`` sampling, it is the top-level ``count``
    (defaulting to 1 when unset). Used by :meth:`SimulationClient.protocol`
    to refuse multi-simulation DOEs before billing them.
    """
    if doe.sampling == "grid":
        total = 1
        for row in doe.rows:
            if row.values is not None:
                total *= len(row.values)
            elif row.count is not None:
                total *= row.count
            else:
                raise ValueError(
                    f"DOE row {row.name!r} is missing 'values' (discrete) or "
                    "'count' (range) — cannot compute simulation count."
                )
        return total
    return doe.count or 1


#: Ids per ``POST /simulations/statuses`` request: few enough for the server to look
#: up in one query.
_STATUSES_PAGE_SIZE = 100

#: Requests in flight at once while polling a batch. One at a time, a poll of a
#: large sweep outlasted the wait between polls.
_POLL_WORKERS = 8


def _describe_config_errors(error: ValidationError, prefix: tuple = ()) -> str:
    """Turn a config ``ValidationError`` into one readable line per problem.

    Pydantic's own rendering echoes the whole input back, which buries the
    problem and can be long for an inline protocol. ``prefix`` is the config
    key the validated value sat under, when it was validated on its own.
    """
    problems = []
    unknown_top_level_key = False
    for item in error.errors():
        loc = (*prefix, *item["loc"])
        location = ".".join(str(part) for part in loc)
        if item["type"] == "extra_forbidden":
            problems.append(f"Unknown config key '{location}'.")
            unknown_top_level_key |= len(loc) == 1
        else:
            message = item["msg"].removeprefix("Value error, ")
            problems.append(f"{location}: {message}" if location else message)
    if unknown_top_level_key:
        valid = ", ".join(sorted(ProtocolSimulationBatchRequest.model_fields))
        problems.append(f"Valid top-level keys: {valid}.")
    return "Invalid simulation config: " + " ".join(problems)


def _parse_parameters(
    experiment_parameters: dict[str, Any],
    conditions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Experiment parameters to parse an inline protocol into a template with.

    Parsing only adds the initial temperature/SOC ``input[...]`` references for
    keys it is given, so a key set only inside conditions (each condition's
    ``experiment_parameters``) must reach it too, or those runs silently start from
    the protocol's own initial state.
    """
    merged: dict[str, Any] = {}
    for condition in conditions:
        for name, value in condition.items():
            merged.setdefault(name, value)
    return {**merged, **experiment_parameters}


class SimulationClient:
    """Client for running simulations."""

    def __init__(self, client: Any) -> None:
        """Initialize the SimulationClient.

        Parameters
        ----------
        client : Any
            The HTTP client instance for making API requests.
        """
        self.client = client

    def protocol(self, config: dict[str, Any]) -> SimulationResponse:
        """Create a single protocol-based simulation.

        Delegates to :meth:`protocol_batch` and returns the single result. Pass
        the same config fields as :meth:`protocol_batch`, plus the
        single-simulation convenience field ``design_parameters`` — a flat
        mapping of numbers, sent as a one-row discrete DOE, or with any
        :class:`ParameterTable` value, sent as a single condition.

        Parameters
        ----------
        config : dict[str, Any]
            Configuration dictionary containing:

            - parameterized_model: one of
                - a quick-model dict ``{"capacity": <Ah>, "chemistry": <name>}``
                  (builds a system ECM; no base ``model_id``),
                - a ``QuickModelConfig``,
                - a full model dict ``{"model_id": ..., "parameters": {...}}``, or
                - a parameterized-model ID string.
            - protocol_experiment: ProtocolExperimentConfig dict with
              protocol and name fields
            - protocol_id: id of a saved protocol, in place of
              ``protocol_experiment`` (provide exactly one)
            - experiment_parameters: Optional dict with the protocol's inputs,
              e.g. ``{"Initial SOC [%]": 50, "Temperature [°C]": 25}``, and
              ``"Initial hysteresis state"`` (-1 after a discharge, 0 average,
              1 after a charge) for a model with hysteresis
            - design_parameters: Optional ``dict[str, float | ParameterTable]``
              — design parameter overrides for this single simulation. A
              function-valued parameter takes a table ``{"x": [...], "y":
              [...]}`` (or a ``ParameterTable``).
            - max_backward_jumps: Optional int
            - study_id: Optional str
            - extra_variables: Optional list[str] — extra variables to
              include in simulation output
            - simulation_settings: Optional dict or ``SimulationSettings`` —
              per-run numerics (``solver`` / ``var_pts`` / ``submesh_types`` /
              ``spatial_methods`` / ``discretisation_kwargs``) overriding the
              parameterized model's own settings key by key, for this call's
              runs only. Send only the
              keys you mean to change: restating the model's own settings
              still counts as different numerics, so the run is not
              deduplicated against one that sent none.
            - operating_limit: Optional ``PeakPowerSpec`` or
              ``OperatingLimitSpec`` (or its dict form) — run at the limit of one
              protocol input (peak power, maximum flight time) found by
              bisection; the limit is reported in the simulation's metrics. See
              :class:`ProtocolSimulationBatchRequest` for the two kinds.
            - force_rerun: Optional bool — solve again instead of reusing an
              identical run in the project, restarting it under the same id.

        Returns
        -------
        SimulationResponse
            Response containing simulation_id and job_id.

        Raises
        ------
        ValueError
            If the configuration is invalid, both ``design_parameters`` and
            ``design_parameters_doe`` are supplied, or a multi-row
            ``design_parameters_doe`` is supplied (use :meth:`protocol_batch`
            for multi-simulation DOE).
        """
        config = dict(config)
        if "conditions" in config:
            raise ValueError(
                "protocol() runs one simulation and does not take 'conditions'. "
                "Set its inputs with 'experiment_parameters' and "
                "'design_parameters', or use protocol_batch() for a list of runs."
            )
        design_parameters = config.pop("design_parameters", None)
        existing_doe = config.get("design_parameters_doe")
        if design_parameters is not None and existing_doe is not None:
            raise ValueError(
                "Pass either 'design_parameters' (single-sim convenience) "
                "or 'design_parameters_doe' (DOE), not both."
            )
        if design_parameters and _has_table(design_parameters):
            # A DOE row is numeric, so a table goes as the run's one condition.
            config["conditions"] = [{"design_parameters": design_parameters}]
            return self.protocol_batch(config)[0]
        if design_parameters is not None:
            doe = (
                _design_parameters_to_single_row_doe(design_parameters)
                if design_parameters
                else None
            )
        elif existing_doe is not None:
            try:
                doe = DesignParametersDOE.model_validate(existing_doe)
            except ValidationError as e:
                raise ValueError(
                    _describe_config_errors(e, prefix=("design_parameters_doe",))
                ) from None
        else:
            doe = None

        if doe is not None:
            expected = expected_doe_simulation_count(doe)
            if expected != 1:
                raise ValueError(
                    f"protocol() is single-simulation, but the supplied DOE "
                    f"would produce {expected} simulations. Use "
                    "protocol_batch() for multi-simulation DOE runs."
                )
            config["design_parameters_doe"] = doe.model_dump(exclude_none=True)

        results = self.protocol_batch(config)
        return results[0]

    def protocol_batch(self, config: dict[str, Any]) -> list[SimulationResponse]:
        """Create multiple protocol-based simulations using DOE.

        Uses a two-step flow: first parses the protocol and creates an experiment
        template (``POST /protocols/parse-to-template``), then runs the batch
        (``POST /simulations/with-template/batch``). A saved ``protocol_id`` is
        already a template, so it skips the parse step.

        Parameters
        ----------
        config : dict[str, Any]
            Configuration dictionary containing:

            - parameterized_model: one of
                - a quick-model dict ``{"capacity": <Ah>, "chemistry": <name>}``
                  (builds a system ECM; no base ``model_id``),
                - a ``QuickModelConfig``,
                - a full model dict ``{"model_id": ..., "parameters": {...}}``, or
                - a parameterized-model ID string.
            - protocol_experiment: ProtocolExperimentConfig dict with
              protocol and name fields
            - protocol_id: id of a saved protocol, in place of
              ``protocol_experiment`` (provide exactly one)
            - design_parameters_doe: DesignParametersDOE dict
            - conditions: Optional list of ``{"experiment_parameters": {...},
              "design_parameters": {...}}`` dicts — one simulation per entry,
              in place of ``design_parameters_doe``. Top-level
              ``experiment_parameters`` fill in whatever a condition omits.
            - experiment_parameters: Optional dict
            - max_backward_jumps: Optional int
            - study_id: Optional str
            - extra_variables: Optional list[str] — extra variables to
              include in simulation output
            - simulation_settings: Optional dict or ``SimulationSettings`` —
              per-run numerics (``solver`` / ``var_pts`` / ``submesh_types`` /
              ``spatial_methods`` / ``discretisation_kwargs``) overriding the
              parameterized model's own settings key by key, for this call's
              runs only. Send only the
              keys you mean to change: restating the model's own settings
              still counts as different numerics, so the run is not
              deduplicated against one that sent none.
            - operating_limit: Optional ``PeakPowerSpec`` or
              ``OperatingLimitSpec`` (or its dict form) — run at the limit of one
              protocol input (peak power, maximum flight time) found by
              bisection; the limit is reported in the simulation's metrics. See
              :class:`ProtocolSimulationBatchRequest` for the two kinds.
            - force_rerun: Optional bool — solve again instead of reusing an
              identical run in the project, restarting it under the same id.

        Returns
        -------
        list[SimulationResponse]
            List of responses, each containing simulation_id and job_id.

        Raises
        ------
        ValueError
            If the configuration is invalid.
        """
        if "design_parameters" in config:
            raise ValueError(
                "protocol_batch() does not take 'design_parameters', which sets one "
                "run's inputs in protocol(). Give each run its own with "
                "'conditions', or sweep them with 'design_parameters_doe'."
            )
        try:
            validated_config = ProtocolSimulationBatchRequest(
                **normalize_simulation_settings(config)
            )
        except ValidationError as e:
            raise ValueError(_describe_config_errors(e)) from None

        experiment_parameters = validated_config.experiment_parameters or {}

        if validated_config.protocol_id is not None:
            # No client-default fallback: the backend uses the template's own
            # project, which the client default need not match.
            template_id: str = validated_config.protocol_id
            project_id = validated_config.project_id
        else:
            # The parsed protocol becomes a project-scoped template, so the
            # backend requires a project here.
            protocol_experiment = cast(
                ProtocolExperimentConfig, validated_config.protocol_experiment
            )
            project_id = resolve_project_id(self.client, validated_config.project_id)
            template_id = self._parse_to_template(
                protocol_experiment.model_dump(),
                _parse_parameters(
                    experiment_parameters,
                    [
                        c.experiment_parameters
                        for c in validated_config.conditions or []
                    ],
                ),
                cast(str, project_id),
            )

        # Step 2: run the batch against the resolved template
        batch_payload: dict[str, Any] = {
            "parameterized_model": _normalize_parameterized_model(
                validated_config.parameterized_model
            ),
            "experiment_template_id": template_id,
            "experiment_parameter_sets": [experiment_parameters],
            "conditions": [
                {
                    "experiment_parameters": {
                        **experiment_parameters,
                        **condition.experiment_parameters,
                    },
                    # Dumped, so a ParameterTable goes as its JSON form.
                    "design_parameters": condition.model_dump(
                        mode="json", include={"design_parameters"}
                    )["design_parameters"],
                }
                for condition in validated_config.conditions
            ]
            if validated_config.conditions
            else None,
            "design_parameters_doe": validated_config.design_parameters_doe.model_dump(
                exclude_none=True
            )
            if validated_config.design_parameters_doe
            else None,
            "max_backward_jumps": validated_config.max_backward_jumps,
            "study_id": validated_config.study_id,
            "extra_variables": validated_config.extra_variables,
            "outputs_only": validated_config.outputs_only,
            "keep_partial_on_solver_error": (
                validated_config.keep_partial_on_solver_error
            ),
            "simulation_settings": validated_config.simulation_settings,
            "operating_limit": _operating_limit_payload(
                validated_config.operating_limit
            ),
            # Scopes a quick model's parameterized model to the project; the
            # backend rejects a quick model that has no project to belong to.
            "project_id": project_id,
            "force_rerun": validated_config.force_rerun or None,
        }
        # Strip None values so the backend uses its own defaults
        batch_payload = {k: v for k, v in batch_payload.items() if v is not None}

        batch_endpoint = "/simulations/with-template/batch"
        response_data = self.client.post(batch_endpoint, json_payload=batch_payload)
        if not isinstance(response_data, list):
            msg = (
                f"Unexpected response format from {batch_endpoint}: expected a "
                f"list, got {type(response_data).__name__}"
            )
            raise ValueError(msg)
        return [
            SimulationResponse(**{**item, "protocol_id": template_id})
            for item in response_data
        ]

    def _parse_to_template(
        self,
        protocol_experiment: dict[str, Any],
        experiment_parameters: dict[str, Any],
        project_id: str,
    ) -> str:
        """Save an inline protocol to ``project_id``, or find it there; return its id.

        Identical content returns the protocol already saved. Two requests creating
        one new protocol at once race for its name, and the loser gets a 409, so a
        caller submitting several batches with one new protocol resolves it here
        first and sends its id as ``protocol_id``.
        """
        response = self.client.post(
            "/protocols/parse-to-template",
            json_payload={
                "protocol_experiment": protocol_experiment,
                "experiment_parameters": experiment_parameters,
                "project_id": project_id,
            },
        )
        return response["template_id"]

    def list(
        self,
        parameterized_model_id: str | None = None,
        study_id: str | None = None,
        *,
        protocol_id: str | None = None,
        state: Literal["queued", "running", "completed", "failed"] | None = None,
        summary: bool = False,
        limit: int | None = None,
        offset: int | None = None,
    ) -> list[dict[str, Any]] | PaginatedList[dict[str, Any]]:
        """List simulations of a parameterized model, a study, or a protocol.

        Scope by at most one of ``parameterized_model_id`` or ``study_id``,
        optionally narrowed to one saved protocol with ``protocol_id``; or by
        ``protocol_id`` alone. Newest first.

        Parameters
        ----------
        parameterized_model_id : str, optional
            Filter simulations belonging to this parameterized model.
        study_id : str, optional
            Filter simulations assigned to this study.
        protocol_id : str, optional
            Filter simulations that ran this saved protocol. Combines with
            either of the other two, e.g. every run of one model on one protocol.
        state : {"queued", "running", "completed", "failed"}, optional
            Only runs in this state. ``failed`` includes canceled runs.
        summary : bool, optional
            Leave out each run's ``metrics``, which are most of a listing's
            size. Defaults to False.
        limit : int, optional
            Maximum simulations to return (1-1000). The server defaults to 100.
        offset : int, optional
            Number of simulations to skip.

        Returns
        -------
        list[dict[str, Any]] | PaginatedList[dict[str, Any]]
            Simulation summaries. A :class:`PaginatedList` carrying ``.total``
            when ``limit`` or ``offset`` is given, otherwise a plain list.

        Raises
        ------
        ValueError
            If both ``parameterized_model_id`` and ``study_id`` are given, or
            none of the three scopes is.
        """
        if parameterized_model_id and study_id:
            raise ValueError(
                "Pass at most one of 'parameterized_model_id' or 'study_id'; "
                "'protocol_id' may be combined with either."
            )
        if not (parameterized_model_id or study_id or protocol_id):
            raise ValueError(
                "Provide 'parameterized_model_id', 'study_id' or 'protocol_id'."
            )
        endpoint = _build_endpoint(
            "/simulations",
            {
                "parameterized_model_id": parameterized_model_id,
                "study_id": study_id,
                "experiment_template_id": protocol_id,
                "state": state,
                "summary": "true" if summary else None,
                "limit": limit,
                "offset": offset,
            },
        )
        # The endpoint returns {simulations: [...], model_scalar_parameters: {...}}
        page = _parse_list_response(self.client.get(endpoint), dict, key="simulations")
        if limit is None and offset is None:
            return page.items
        return page

    def get(self, simulation_id: str, summary: bool = False) -> dict[str, Any]:
        """Get a specific simulation by ID.

        Parameters
        ----------
        simulation_id : str
            The UUID of the simulation to retrieve.
        summary : bool, optional
            If True, return the run's status, model, protocol and inputs without
            its resolved parameters or simulation data. Defaults to False.

        Returns
        -------
        dict[str, Any]
            Simulation object with full joined data including model, experiment,
            and simulation_data (null if not completed).
        """
        endpoint = f"/simulations/{simulation_id}"
        if summary:
            endpoint += "?summary=true"
        response_data = self.client.get(endpoint)
        return cast(dict[str, Any], response_data)

    def delete(self, simulation_id: str) -> None:
        """Delete a simulation and its stored result data.

        Parameters
        ----------
        simulation_id : str
            The UUID of the simulation to delete.
        """
        self.client.delete(f"/simulations/{simulation_id}")

    def get_statuses(
        self, simulation_ids: list[str], *, deadline: float | None = None
    ) -> list[dict[str, Any]]:
        """Get the job status of many simulations, in one request per 100 ids.

        Much cheaper than calling :meth:`get` per simulation when polling a
        batch: only the status of each simulation's job is returned, not the
        joined simulation record.

        Parameters
        ----------
        simulation_ids : list[str]
            Ids of the simulations to check.
        deadline : float | None, optional
            ``time.monotonic()`` value no retry may outlast, for a caller that must
            answer by then. A request that fails with a 5xx or read timeout is sent
            again only before it, and timed to end by it. Defaults to None, for the
            client's usual retries.

        Returns
        -------
        list[dict[str, Any]]
            One ``{"simulation_id", "status", "error", "error_code",
            "updated_at"}`` item per simulation that exists, is visible to the
            caller, and has a job. Ids that match none are omitted, so compare
            against the ids you asked for. ``status`` is the job status
            (``pending``, ``waiting``, ``processing``, ``completed``,
            ``failed`` or ``canceled``).
        """
        pages = [
            simulation_ids[start : start + _STATUSES_PAGE_SIZE]
            for start in range(0, len(simulation_ids), _STATUSES_PAGE_SIZE)
        ]

        def fetch(page: list[str]) -> list[dict[str, Any]]:
            return self.client.post(
                "/simulations/statuses",
                json_payload={"simulation_ids": page, "limit": len(page)},
                read_only=True,
                deadline=deadline,
            )

        if len(pages) <= 1:
            return [item for page in pages for item in fetch(page)]
        with ThreadPoolExecutor(max_workers=_POLL_WORKERS) as pool:
            return [item for items in pool.map(fetch, pages) for item in items]

    def submit(
        self,
        simulation: Any,
        t_eval: Any = None,
        *,
        initial_soc: float | str | None = None,
        inputs: dict[str, float] | None = None,
        solver: Any = None,
        calc_esoh: bool | None = None,
        save_at_cycles: int | list[int] | None = None,
        direction: str | None = None,
        t_interp: Any = None,
        project_id: str | None = None,
        study_id: str | None = None,
        force_rerun: bool = False,
        outputs_only: bool = True,
        timeout: float = 600,
        poll_interval: float = 2,
    ) -> RemoteSolution:
        """Run a ``pybamm.Simulation`` on Ionworks and return its solution at once.

        The model, parameter values and experiment (or ``t_eval``) are sent as data
        and rebuilt on the server, so no Python code leaves this machine. A built-in
        ``pybamm.lithium_ion`` model maps to a model in the project by class and
        options; any other model, or a built-in one edited after construction, is
        serialised with pybamm and uploaded to the project once. An identical
        earlier run in the project is reused instead of re-solved, unless
        ``force_rerun`` is set.

        Parameters
        ----------
        simulation : pybamm.Simulation
            The simulation to run. Its ``solver``, ``var_pts``, ``submesh_types``
            and ``spatial_methods``, where they differ from the model's defaults,
            are sent as the run's ``simulation_settings``.
        t_eval : array-like, optional
            Required without an experiment, starting at 0; the run lasts until its
            last value.
        initial_soc : float or str, optional
            Initial state of charge as a fraction between 0 and 1, or a start
            voltage such as ``"4.0 V"``, as in pybamm. Omitted, the run
            starts from the parameter set's initial concentrations, as a local
            solve does; that needs a full-cell lithium-ion model with one particle
            phase per electrode and a stoichiometry-based OCP.
        inputs : dict[str, float], optional
            Values for parameters set to ``"[input]"``, by parameter name. They are
            sent as the run's design parameters, so runs that differ only in their
            inputs share one parameterized model.
        solver : pybamm.BaseSolver, optional
            Replaces the simulation's solver for this run. The server runs
            ``IDAKLUSolver``, ``AlgebraicSolver`` and ``NonlinearSolver``.
        calc_esoh : bool, optional
            Whether the solution's ``summary_variables`` include the eSOH variables,
            solved locally per cycle, as ``pybamm.Simulation.solve`` does. Defaults
            to the model's ``calc_esoh``.
        save_at_cycles : int or list of int, optional
            Which cycles the solution keeps, as in ``pybamm.Simulation.solve``; the
            others are None in ``cycles`` and left out of ``t`` and every variable,
            but stay in ``summary_variables``. Needs an experiment. Defaults to
            every cycle.
        direction : {"charge", "discharge"}, optional
            With ``initial_soc``, starts each hysteresis electrode on the OCP branch
            that direction leaves it on, as in pybamm. It has no effect on a model
            without OCP hysteresis, or without ``initial_soc``.
        t_interp : array-like, optional
            Times to record the solution at instead of the solver's own, as in
            pybamm; only without an experiment, where each step's ``period`` sets
            them.
        project_id : str, optional
            Project to run in. Defaults to the client's project.
        study_id : str, optional
            Study in the project to add the run to. A run that reuses an identical
            earlier one adds that run, which stays in any study it was already in.
        force_rerun : bool, optional
            Solve again even if an identical run exists in the project, restarting
            it under the same id; its earlier result is replaced. Defaults to False.
        outputs_only : bool, optional
            Store only the run's outputs instead of the solver's states, which are
            far bigger: voltage, current, power, temperature, the capacity, energy
            and step columns, the solver's and the simulation's
            ``output_variables``, and, with an experiment, what
            ``summary_variables`` reads. Reading any other variable raises
            ``KeyError``, as with pybamm's solver ``output_variables``. Defaults to
            True.
        timeout : float, optional
            Seconds the solution waits for the run, or for a variable's evaluation.
            Defaults to 600.
        poll_interval : float, optional
            Seconds between status polls. Defaults to 2.

        Returns
        -------
        RemoteSolution
            Read like a ``pybamm.Solution``; the first read of ``t`` or a variable
            waits for the run. Its ``simulation_id`` rebuilds it in another session
            with :meth:`solution`.

        Raises
        ------
        NotImplementedError
            If the simulation uses something the server cannot run as described
            (e.g. a geometry override, a ``t_eval`` not starting at 0, an
            unsupported solver, or no ``initial_soc`` for a model whose initial
            state cannot be found from its parameter set), raised before anything
            is submitted.
        ValueError
            If ``direction`` is not ``"charge"`` or ``"discharge"``, or
            ``initial_soc`` is a string that is not a voltage such as ``"4.0 V"``.
        RuntimeError
            If the installed pybamm is not the version the server runs.

        Examples
        --------
        >>> sim = pybamm.Simulation(pybamm.lithium_ion.SPM(), experiment=experiment)
        >>> solution = client.simulation.submit(sim, initial_soc=1)
        >>> solution["Voltage [V]"].entries
        """
        from ._pybamm_submit import submit

        return submit(
            self.client,
            simulation,
            t_eval,
            initial_soc=initial_soc,
            inputs=inputs,
            solver=solver,
            calc_esoh=calc_esoh,
            save_at_cycles=save_at_cycles,
            direction=direction,
            t_interp=t_interp,
            project_id=project_id,
            study_id=study_id,
            force_rerun=force_rerun,
            outputs_only=outputs_only,
            timeout=timeout,
            poll_interval=poll_interval,
        )

    def submit_batch(
        self,
        simulations: list[Any],
        t_eval: Any = None,
        *,
        initial_soc: float | str | None = None,
        inputs: dict[str, float] | list[dict[str, float]] | None = None,
        solver: Any = None,
        calc_esoh: bool | None = None,
        save_at_cycles: int | list[int] | None = None,
        direction: str | None = None,
        t_interp: Any = None,
        project_id: str | None = None,
        study_id: str | None = None,
        force_rerun: bool = False,
        outputs_only: bool = True,
        timeout: float = 600,
        poll_interval: float = 2,
    ) -> list[RemoteSolution]:
        """Run several ``pybamm.Simulation`` runs as batch requests, for a sweep.

        Runs differing only in ``inputs`` share one request, a condition each;
        others get a request each. An input that sets the current changes the
        protocol, so sweep rates with one ``pybamm.Experiment`` each. Every run is
        validated before any is submitted.

        Parameters
        ----------
        simulations : list of pybamm.Simulation
            The runs. The same simulation may appear more than once, with different
            ``inputs``.
        t_eval : array-like, optional
            As in :meth:`submit`, for every run.
        initial_soc : float or str, optional
            As in :meth:`submit`, for every run.
        inputs : dict or list of dict, optional
            Values for ``"[input]"`` parameters: one dict for every run, or a list
            with one dict per simulation.
        solver : pybamm.BaseSolver, optional
            Replaces each simulation's solver, as in :meth:`submit`.
        calc_esoh : bool, optional
            As in :meth:`submit`, for every run.
        save_at_cycles : int or list of int, optional
            As in :meth:`submit`, for every run.
        direction : {"charge", "discharge"}, optional
            As in :meth:`submit`, for every run.
        t_interp : array-like, optional
            As in :meth:`submit`, for every run.
        project_id : str, optional
            Project to run in. Defaults to the client's project.
        study_id : str, optional
            As in :meth:`submit`, for every run.
        force_rerun : bool, optional
            As in :meth:`submit`, for every run.
        outputs_only : bool, optional
            As in :meth:`submit`, for every run.
        timeout : float, optional
            Seconds each solution waits for its run. Defaults to 600.
        poll_interval : float, optional
            Seconds between status polls. Defaults to 2.

        Returns
        -------
        list[RemoteSolution]
            One solution per simulation, in order, returned without waiting.

        Raises
        ------
        ValueError
            If ``inputs`` is a list whose length is not the number of simulations,
            or ``initial_soc`` is a string that is not a voltage such as
            ``"4.0 V"``.
        NotImplementedError
            If any run uses something the server cannot run as described; nothing
            is submitted then.
        IonworksError
            If a batch request fails. Runs already submitted still run and are
            billed, so the error carries them as ``solutions`` (one per simulation,
            None where it was not submitted) and ``simulation_ids``.

        Examples
        --------
        >>> name = "Negative particle diffusivity [m2.s-1]"
        >>> pv = pybamm.ParameterValues("Chen2020")
        >>> pv[name] = "[input]"
        >>> sim = pybamm.Simulation(pybamm.lithium_ion.SPM(), parameter_values=pv)
        >>> solutions = client.simulation.submit_batch(
        ...     [sim] * 3,
        ...     [0, 3600],
        ...     initial_soc=1,
        ...     inputs=[{name: x} for x in (1e-14, 3.3e-14, 1e-13)],
        ... )
        """
        from ._pybamm_submit import Run, submit_batch

        if isinstance(inputs, list):
            if len(inputs) != len(simulations):
                raise ValueError(
                    f"inputs has {len(inputs)} entries for {len(simulations)} "
                    "simulations; give one dict per simulation, or a single dict "
                    "for all of them."
                )
            per_run = inputs
        else:
            per_run = [inputs] * len(simulations)
        return submit_batch(
            self.client,
            [
                Run(
                    simulation=simulation,
                    t_eval=t_eval,
                    initial_soc=initial_soc,
                    inputs=run_inputs,
                    solver=solver,
                    calc_esoh=calc_esoh,
                    save_at_cycles=save_at_cycles,
                    direction=direction,
                    t_interp=t_interp,
                )
                for simulation, run_inputs in zip(simulations, per_run, strict=True)
            ],
            project_id=project_id,
            study_id=study_id,
            force_rerun=force_rerun,
            outputs_only=outputs_only,
            timeout=timeout,
            poll_interval=poll_interval,
        )

    def solution(
        self,
        simulation_id: str,
        *,
        period: float | list[list[float | None]] | None = None,
        timeout: float = 600,
        poll_interval: float = 2,
        experiment: bool = True,
    ) -> RemoteSolution:
        """Return the pybamm-style solution of a submitted simulation.

        Use it to collect a run from :meth:`submit` in another session.

        Parameters
        ----------
        simulation_id : str
            Id of the simulation, e.g. ``RemoteSolution.simulation_id``.
        period : float or list of list of (float or None), optional
            Recording interval to resample each step at, in seconds, as the
            experiment's ``period`` did: one for every step, or one list per
            experiment cycle with one entry per step, as for :class:`RemoteSolution`.
            Defaults to the stored times.
        timeout : float, optional
            Seconds to wait for the run, or for a variable's evaluation. Defaults
            to 600.
        poll_interval : float, optional
            Seconds between status polls. Defaults to 2.
        experiment : bool, optional
            Whether the run came from a ``pybamm.Experiment``. Pass False for a plain
            solve so ``cycles`` is empty, as in pybamm. Defaults to True.

        Returns
        -------
        RemoteSolution
            The solution; the first read waits for the run if it has not finished.
        """
        return RemoteSolution(
            self.client,
            simulation_id,
            period=period,
            timeout=timeout,
            poll_interval=poll_interval,
            experiment=experiment,
        )

    def get_result(self, simulation_id: str) -> SimulationResult:
        """Get simulation data/result for a completed simulation.

        Downloads ``time_series.parquet`` and ``steps.parquet`` via signed-URL
        redirects, and loads ``metrics`` from the simulation record. Callers
        see the same :class:`SimulationResult` shape as before.

        Columns follow the Ionworks convention: ``"Discharge capacity [A.h]"`` and
        ``"Charge capacity [A.h]"`` are positive and restart at zero on every step.
        A :class:`RemoteSolution` from :meth:`submit` reports pybamm's signed,
        continuous capacity under the same name instead.

        Parameters
        ----------
        simulation_id : str
            The UUID of the simulation.

        Returns
        -------
        SimulationResult
            Typed result with ``time_series`` and ``steps`` as DataFrames and
            ``metrics`` as a plain dict. DataFrame type (polars or pandas)
            follows the active backend set via ``set_dataframe_backend()``.

        Raises
        ------
        IonworksError
            If the API request fails. A 404 typically means the result is not
            yet available (simulation still running, queued, or legacy data
            not yet upgraded to parquet). Other status codes indicate
            authentication failures, server errors, or a missing simulation
            ID.
        """
        with ThreadPoolExecutor(max_workers=3) as pool:
            ts_fut = pool.submit(self._time_series, simulation_id)
            steps_fut = pool.submit(self.get_steps, simulation_id)
            # Only metrics are read, and the summary has them.
            sim_fut = pool.submit(self.get, simulation_id, summary=True)
            time_series = ts_fut.result()
            steps = steps_fut.result()
            simulation = sim_fut.result()

        metrics = simulation.get("metrics") or {}
        return SimulationResult(
            time_series=time_series,
            steps=steps,
            metrics=metrics,
        )

    def get_steps(self, simulation_id: str) -> DataFrame:
        """Get a completed simulation's step-level summary, one row per step.

        The ``steps`` frame of :meth:`get_result` without downloading the time
        series, which is far larger.

        Parameters
        ----------
        simulation_id : str
            The UUID of the simulation.

        Returns
        -------
        DataFrame
            Step summary with ``Delta capacity [A.h]`` and ``Delta energy [W.h]``
            added, in the active dataframe backend.

        Raises
        ------
        IonworksError
            If the request fails; a 404 means the result is not ready yet.
        """
        raw = self.client.request_raw(
            "GET", f"/simulations/{simulation_id}/steps/download"
        )
        return ensure_steps_delta_columns(parquet_to_dataframe(raw))

    def spatial_variable(
        self, simulation_id: str, variable: str, times: list[float]
    ) -> dict[str, Any]:
        """Evaluate a variable on a 1D or 2D mesh at ``times``, on its own mesh points.

        Most callers read spatial variables from a :class:`RemoteSolution` instead.

        Parameters
        ----------
        simulation_id : str
            The UUID of a completed simulation.
        variable : str
            PyBaMM variable name with one or two spatial dimensions, e.g.
            ``"Electrolyte concentration [mol.m-3]"``.
        times : list of float
            Times in the run's ``Time [s]``, at most 20,000. A step's start given twice
            is read on both sides: the first copy from the step ending there.

        Returns
        -------
        dict
            ``axes`` (each with ``name``, ``domain``, the ``points`` the values sit on
            and the mesh ``edges``, in metres), ``domains``, ``internal_boundaries``,
            ``times``, and ``values``: base64 little-endian float64 entries of shape
            ``shape``, spatial axes in pybamm's order then time.

        Raises
        ------
        IonworksError
            400 if the variable is unknown, a scalar, not on a 1D or 2D finite-volume
            mesh, or too large for that many times; 404 if the run stored no states.
        """
        return self.client.post(
            f"/simulations/{simulation_id}/spatial-variable",
            {"variable": variable, "times": list(times)},
            read_only=True,
        )

    def _time_series(self, simulation_id: str) -> DataFrame:
        """The ``time_series`` frame of :meth:`get_result`, downloaded alone.

        A ``RemoteSolution`` reads only the time series, so it skips the steps
        download and the record read that ``get_result`` adds.

        Parameters
        ----------
        simulation_id : str
            The UUID of a completed simulation.

        Returns
        -------
        DataFrame
            The stored time series with its capacity columns, in the active
            dataframe backend.
        """
        raw = self.client.request_raw(
            "GET", f"/simulations/{simulation_id}/time_series/download"
        )
        return ensure_time_series_capacity_columns(parquet_to_dataframe(raw))

    def _summary_variables(self, simulation_id: str) -> dict[str, Any] | None:
        """The pybamm summary variables stored with a completed run, one per cycle.

        A ``RemoteSolution`` reads its ``summary_variables`` from them instead of
        downloading the whole time series.

        Parameters
        ----------
        simulation_id : str
            The UUID of a completed simulation.

        Returns
        -------
        dict[str, numpy.ndarray] or None
            Each stored summary variable by name, or None for a run stored without
            them (or a server that does not store them).

        Raises
        ------
        IonworksError
            If the request fails for any reason other than there being no summary.
        """
        try:
            raw = self.client.request_raw(
                "GET", f"/simulations/{simulation_id}/summary_variables"
            )
        except IonworksError as error:
            if error.status_code == 404:
                return None
            raise
        frame = pl.read_parquet(io.BytesIO(raw))
        return {name: frame[name].to_numpy() for name in frame.columns}

    def _read_outcome(
        self, sim_id: str, status: str | None = None
    ) -> dict[str, Any] | JobResponse | None:
        """Read how a simulation that is no longer running ended.

        Parameters
        ----------
        sim_id : str
            A simulation the status poll did not report as running.
        status : str, optional
            The job status the status poll reported for it, or None when the poll
            reported none (the simulation has no job, or the server is older).

        Returns
        -------
        dict[str, Any] | JobResponse | None
            The completed simulation (or legacy results with no status), the job
            if it failed or was canceled, or None if neither shows yet.
        """
        # A completed poll needs only the full record. A rerun can replace its job
        # between reads, so use that record's own status to decide the outcome.
        if status == "completed":
            record = self.get(sim_id)
        else:
            # The summary has the job's id and status and leaves out the parameters.
            record = self.get(sim_id, summary=True)
            status = record.get("status")
            # Legacy inline results are visible only on the full record.
            if status in ("completed", None) or _has_results(record):
                record = self.get(sim_id)

        status = record.get("status")
        if status in _RUNNING_STATUSES:
            return None
        if status == "completed" or (status is None and _has_results(record)):
            return record

        job_id = record.get("job_id")
        if job_id:
            job = self.client.job.get(job_id)
            if job.is_failed:
                # The run's page, for the error that reports its failure.
                return job.model_copy(update={"simulation_url": record.get("url")})
        return None

    def _poll_simulations(
        self,
        simulation_ids: list[str],
        timeout: int,
        poll_interval: int,
        verbose: bool,
    ) -> tuple[dict[str, dict[str, Any]], dict[str, JobResponse]]:
        """Poll simulations until all complete/fail or timeout is reached.

        Parameters
        ----------
        simulation_ids : list[str]
            List of simulation IDs to poll.
        timeout : int
            Maximum time to wait in seconds.
        poll_interval : int
            Time between polls in seconds.
        verbose : bool
            Whether to print status updates.

        Returns
        -------
        tuple[dict[str, dict[str, Any]], dict[str, JobResponse]]
            A two-element tuple of ``(completed, failed)`` mappings — completed
            holds the simulation payload, failed holds the typed JobResponse
            for each terminally-failed simulation.

        Raises
        ------
        TimeoutError
            If no simulations reach a terminal state within the timeout.
        IonworksError
            Propagated from the underlying simulation or job-status requests.
        """
        timeout_delta = timedelta(seconds=timeout)
        start_time = datetime.now(UTC)
        completed: dict[str, dict[str, Any]] = {}
        failed: dict[str, JobResponse] = {}

        if verbose:
            print(f"Polling for {len(simulation_ids)} simulation(s) completion...")

        while datetime.now(UTC) - start_time < timeout_delta:
            waiting = [
                sim_id
                for sim_id in simulation_ids
                if sim_id not in completed and sim_id not in failed
            ]
            # One request says which runs are still going, so a poll costs the same
            # for a thousand running simulations as for one.
            statuses = {
                item["simulation_id"]: item.get("status")
                for item in self.get_statuses(waiting)
            }
            settled = [
                sim_id
                for sim_id in waiting
                if statuses.get(sim_id) not in _RUNNING_STATUSES
            ]
            outcomes: list[dict[str, Any] | JobResponse | None] = []
            if settled:
                with ThreadPoolExecutor(max_workers=_POLL_WORKERS) as pool:
                    outcomes = list(
                        pool.map(
                            self._read_outcome,
                            settled,
                            [statuses.get(sim_id) for sim_id in settled],
                        )
                    )
            for sim_id, outcome in zip(settled, outcomes, strict=True):
                if isinstance(outcome, JobResponse):
                    failed[sim_id] = outcome
                    if verbose:
                        print(f"  Simulation {sim_id} {_ending(outcome)}")
                elif outcome is not None:
                    completed[sim_id] = outcome

            elapsed = int((datetime.now(UTC) - start_time).total_seconds())
            terminal = len(completed) + len(failed)
            if verbose:
                parts = [f"{len(completed)} completed"]
                if failed:
                    parts.append(f"{len(failed)} failed")
                print(
                    f"  Status: {', '.join(parts)} "
                    f"of {len(simulation_ids)} (elapsed: {elapsed}s)"
                )

            if terminal == len(simulation_ids):
                if verbose and not failed:
                    print("All simulations completed!")
                return completed, failed

            time.sleep(poll_interval)

        # Timeout reached
        if verbose:
            print(
                f"Timeout: {len(completed)} completed, {len(failed)} failed "
                f"of {len(simulation_ids)} within {timeout} seconds"
            )
        if not completed and not failed:
            msg = f"No simulations completed within {timeout} seconds"
            raise TimeoutError(msg)
        return completed, failed

    def wait_for_completion(
        self,
        simulation_id: str | list[str],
        timeout: int = 60,
        poll_interval: int = 2,
        verbose: bool = True,
        raise_on_failure: bool = True,
    ) -> dict[str, Any] | list[dict[str, Any]]:
        """Wait for simulation(s) to complete by polling until done or timeout.

        Parameters
        ----------
        simulation_id : str | list[str]
            Single simulation ID or list of simulation IDs to wait for.
            Can also be a :class:`SimulationResponse` or list of them (the
            ``job_id`` will be extracted automatically for failure detection).
        timeout : int
            Maximum time to wait in seconds (default: 60).
        poll_interval : int
            Time between polls in seconds (default: 2).
        verbose : bool
            Whether to print status updates (default: True).
        raise_on_failure : bool
            Whether to raise :class:`IonworksError` when a simulation's
            job fails or is canceled (default: True).

        Returns
        -------
        dict[str, Any] | list[dict[str, Any]]
            Completed simulation(s). Returns single dict if single ID
            provided, list of dicts if list of IDs provided. Only returns
            completed simulations if timeout is reached.

        Raises
        ------
        TimeoutError
            If timeout is reached before all simulations complete.
        IonworksError
            If a simulation fails and *raise_on_failure* is True. Its
            ``error_code`` is ``"JOB_FAILED"``, and ``data["detail"]`` holds the
            failed simulation's ``status``, ``simulation_id``, ``job_error_code``,
            ``job_error`` and ``url`` (its page in the web app, or None). For a batch, those describe the first failed
            simulation in the order the IDs were given, and
            ``data["detail"]["failures"]`` maps every failed simulation ID to
            its ``status``, ``job_error_code`` and ``job_error``.
        """
        is_single = isinstance(simulation_id, str)
        simulation_ids = [simulation_id] if is_single else simulation_id  # type: ignore[list-item]

        completed, failed = self._poll_simulations(
            simulation_ids, timeout, poll_interval, verbose
        )

        if is_single:
            sid = simulation_ids[0]
            if sid in failed and raise_on_failure:
                job = failed[sid]
                raise _job_failed_error(
                    f"Simulation {sid} {_ending(job)}",
                    job_error_code=job.error_code,
                    job_error=job.error,
                    status=job.status,
                    simulation_id=sid,
                    url=getattr(job, "simulation_url", None),
                )
            if sid not in completed:
                if sid in failed:
                    return failed[sid].model_dump()
                msg = f"Simulation {sid} did not complete within {timeout} seconds"
                raise TimeoutError(msg)
            return completed[sid]

        # Batch mode
        if failed:
            if raise_on_failure:
                failure_msgs = []
                for sid, job in failed.items():
                    failure_msgs.append(f"  {sid}: {_ending(job)}")
                msg = f"{len(failed)} simulation(s) failed:\n" + "\n".join(failure_msgs)
                # ``failed`` is in the order the polls saw each failure; the top
                # level follows the order the caller gave the IDs instead.
                first_sid = next(sid for sid in simulation_ids if sid in failed)
                first = failed[first_sid]
                raise _job_failed_error(
                    msg,
                    job_error_code=first.error_code,
                    job_error=first.error,
                    status=first.status,
                    simulation_id=first_sid,
                    url=getattr(first, "simulation_url", None),
                    failures={
                        sid: {
                            "status": job.status,
                            "job_error_code": job.error_code,
                            "job_error": job.error,
                        }
                        for sid, job in failed.items()
                    },
                )
            import warnings

            warnings.warn(
                f"{len(failed)} simulation(s) failed and were excluded from "
                f"results: {list(failed)}",
                stacklevel=2,
            )
        return [completed[sim_id] for sim_id in simulation_ids if sim_id in completed]
