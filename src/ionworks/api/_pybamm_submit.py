"""Submit a pybamm.Simulation to Ionworks as data and return its lazy solution."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
from numbers import Number
import threading
from typing import TYPE_CHECKING, Any, cast
import warnings

from . import _pybamm_translate as translate
from ._project_id import resolve_project_id
from ._pybamm_models import resolve_custom_model_id, resolve_model_id
from .pybamm_solution import RemoteSolution

if TYPE_CHECKING:
    import pybamm

#: The server's pybamm version, per API URL, once fetched; None when it reported none.
_server_pybamm_versions: dict[str, str | None] = {}

#: Uploaded model ids, by project and model structure: each ``pybamm.Simulation``
#: copies its model, so keying on the object would never hit.
_custom_models: dict[tuple[str, str], str] = {}
#: One lock per cache key, so runs of one model submitted at once upload it once.
_custom_model_locks: dict[tuple[str, str], threading.Lock] = {}
_custom_model_locks_guard = threading.Lock()


@dataclass(frozen=True)
class Run:
    """One run of a batch: a simulation and the ``solve`` arguments it runs with."""

    simulation: pybamm.Simulation
    t_eval: Sequence[float] | None = None
    initial_soc: float | None = None
    inputs: Mapping[str, float] | None = None
    solver: pybamm.BaseSolver | None = None


@dataclass(frozen=True)
class _Prepared:
    #: The single-run ``protocol`` config.
    payload: dict[str, Any]
    #: The experiment's recording interval, for the solution to resample at.
    period: float | None


@dataclass(frozen=True)
class _ModelPart:
    """What a run takes from its simulation and solver alone, not its inputs."""

    parameterized_model: dict[str, Any]
    settings: dict[str, Any] | None


#: Config keys that differ between runs one batch request can carry; every other key
#: must match for runs to share a request.
_PER_RUN_KEYS = ("experiment_parameters", "design_parameters")


def submit(
    client: Any,
    simulation: pybamm.Simulation,
    t_eval: Sequence[float] | None = None,
    *,
    initial_soc: float,
    inputs: Mapping[str, float] | None = None,
    solver: pybamm.BaseSolver | None = None,
    project_id: str | None = None,
    timeout: float = 600,
    poll_interval: float = 2,
) -> RemoteSolution:
    """Run a ``pybamm.Simulation`` on Ionworks; see ``SimulationClient.submit``."""
    prepared = _prepare(
        client,
        Run(simulation, t_eval, initial_soc, inputs, solver),
        project_id,
    )
    response = client.simulation.protocol(prepared.payload)
    return RemoteSolution(
        client,
        response.simulation_id,
        period=prepared.period,
        timeout=timeout,
        poll_interval=poll_interval,
    )


def submit_batch(
    client: Any,
    runs: Sequence[Run],
    *,
    project_id: str | None = None,
    timeout: float = 600,
    poll_interval: float = 2,
) -> list[RemoteSolution]:
    """Run several simulations on Ionworks; see ``SimulationClient.submit_batch``.

    Runs that differ only in ``initial_soc`` and ``inputs`` share one model,
    parameter set and protocol, and go out as one batch request with a condition
    each. Every run is checked before any is submitted.
    """
    if not runs:
        return []
    project_id = cast(str, resolve_project_id(client, project_id))
    # A sweep repeats one simulation: resolve its model and parameters once.
    distinct = {(id(r.simulation), id(r.solver)): r for r in runs}
    with ThreadPoolExecutor(max_workers=min(8, len(runs))) as pool:
        parts = dict(
            zip(
                distinct,
                pool.map(
                    lambda r: _model_part(client, r.simulation, r.solver, project_id),
                    distinct.values(),
                ),
                strict=True,
            )
        )
        prepared = list(
            pool.map(
                lambda r: _prepare(
                    client, r, project_id, parts[(id(r.simulation), id(r.solver))]
                ),
                runs,
            )
        )

    groups: dict[str, list[int]] = {}
    for index, item in enumerate(prepared):
        key = json.dumps(_shared_config(item.payload), sort_keys=True, default=str)
        groups.setdefault(key, []).append(index)

    def send(indices: list[int]) -> list[str]:
        config = _shared_config(prepared[indices[0]].payload)
        config["conditions"] = [
            {key: prepared[i].payload.get(key, {}) for key in _PER_RUN_KEYS}
            for i in indices
        ]
        responses = client.simulation.protocol_batch(config)
        if len(responses) != len(indices):
            raise RuntimeError(
                f"The batch request for {len(indices)} runs returned "
                f"{len(responses)} simulations."
            )
        return [response.simulation_id for response in responses]

    simulation_ids: list[str | None] = [None] * len(runs)
    with ThreadPoolExecutor(max_workers=min(8, len(groups))) as pool:
        for indices, ids in zip(
            groups.values(), pool.map(send, groups.values()), strict=True
        ):
            for index, simulation_id in zip(indices, ids, strict=True):
                simulation_ids[index] = simulation_id
    return [
        RemoteSolution(
            client,
            cast(str, simulation_id),
            period=item.period,
            timeout=timeout,
            poll_interval=poll_interval,
        )
        for simulation_id, item in zip(simulation_ids, prepared, strict=True)
    ]


def _shared_config(payload: dict[str, Any]) -> dict[str, Any]:
    """The part of a run's config that runs must share to go in one batch request."""
    return {k: v for k, v in payload.items() if k not in _PER_RUN_KEYS}


def _model_part(
    client: Any,
    simulation: pybamm.Simulation,
    solver: pybamm.BaseSolver | None,
    project_id: str,
) -> _ModelPart:
    """Resolve a simulation's model, parameter set and numerics, refusing what cannot
    run."""
    model = simulation._unprocessed_model
    translate.validate_model_events(model)
    settings = translate.simulation_settings(simulation, solver)
    _check_pybamm_version(client)
    # Stored with its input parameters; the inputs travel as design parameters.
    parameters = translate.parameters_json(simulation._unprocessed_parameter_values)
    model_id = _model_id(client, model, project_id)
    return _ModelPart(
        {
            "model_id": model_id,
            "parameters": parameters,
            "name": _parameterized_model_name(
                type(model).__name__, model_id, parameters
            ),
        },
        settings,
    )


def _prepare(
    client: Any, run: Run, project_id: str | None, part: _ModelPart | None = None
) -> _Prepared:
    """Translate one run into a ``protocol`` config, refusing what cannot run."""
    simulation, t_eval, inputs = run.simulation, run.t_eval, run.inputs
    initial_soc = run.initial_soc
    if not isinstance(initial_soc, Number) or isinstance(initial_soc, bool):
        raise NotImplementedError(
            f"{translate._POC_LIMIT} a numeric initial_soc (a fraction between 0 "
            f"and 1); got {initial_soc!r}."
        )
    project_id = cast(str, resolve_project_id(client, project_id))
    part = part or _model_part(client, simulation, run.solver, project_id)
    parameter_values = translate.apply_inputs(
        simulation._unprocessed_parameter_values, inputs
    )
    experiment = getattr(simulation, "experiment", None)
    period = translate.experiment_period(experiment)
    protocol = translate.protocol_text(experiment, t_eval, parameter_values)
    payload: dict[str, Any] = {
        "parameterized_model": part.parameterized_model,
        "protocol_experiment": {
            "protocol": protocol,
            "name": translate.protocol_name(experiment, protocol),
        },
        "experiment_parameters": {
            "Temperature [°C]": translate.temperature_c(parameter_values),
            "Initial SOC [%]": float(initial_soc) * 100,
        },
        "project_id": project_id,
    }
    if inputs:
        payload["design_parameters"] = {
            name: float(value) for name, value in inputs.items()
        }
    if part.settings:
        payload["simulation_settings"] = part.settings
    if simulation._output_variables:
        payload["extra_variables"] = list(simulation._output_variables)
    return _Prepared(payload, period)


def _model_id(client: Any, model: pybamm.BaseModel, project_id: str) -> str:
    """Return the model id to run, uploading the model itself when needed."""
    structure = translate.model_structure(model)
    config = translate.model_config(model, structure)
    if config is not None:
        return resolve_model_id(client, config, project_id)
    # The server takes default numerics from the class and options, not equations.
    cls = type(model)
    fingerprint = (cls.__module__, cls.__qualname__, structure, repr(model.options))
    key = (project_id, hashlib.sha256(repr(fingerprint).encode()).hexdigest())
    with _custom_model_locks_guard:
        lock = _custom_model_locks.setdefault(key, threading.Lock())
    with lock:
        if key not in _custom_models:
            _custom_models[key] = resolve_custom_model_id(client, model, project_id)
    return _custom_models[key]


def _check_pybamm_version(client: Any) -> None:
    """Refuse to run when local pybamm differs from the server's.

    The model, parameter values and experiment are built with the local pybamm and
    solved with the server's, so a different version can serialise or behave
    differently. The server's version is fetched once per API URL.

    Raises
    ------
    RuntimeError
        If the installed pybamm is not the version the server runs.
    """
    import pybamm

    api_url = str(getattr(client, "api_url", ""))
    if api_url not in _server_pybamm_versions:
        server = client.pybamm_models().get("pybamm_version")
        _server_pybamm_versions[api_url] = server
        if server is None:
            warnings.warn(
                f"Ionworks did not report its pybamm version, so pybamm "
                f"{pybamm.__version__} could not be checked against it; results may "
                "differ from a local solve if the versions differ.",
                stacklevel=4,
            )
    server = _server_pybamm_versions[api_url]
    if server is not None and server != pybamm.__version__:
        raise RuntimeError(
            f"Ionworks runs pybamm {server}, but pybamm {pybamm.__version__} is "
            f"installed. Install the same version (pip install pybamm=={server}) "
            "so the simulation runs as it would locally."
        )


def _parameterized_model_name(
    model_type: str, model_id: str, parameters: dict[str, Any]
) -> str:
    """Name a parameterized model after its content.

    Names are unique per project, so a constant name would make every new
    parameter set in a sweep collide with the previous ones.
    """
    digest = hashlib.sha256(
        json.dumps(
            {"model_id": model_id, "parameters": parameters},
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ).encode()
    ).hexdigest()[:8]
    return f"{model_type} [{digest}] (pybamm)"
