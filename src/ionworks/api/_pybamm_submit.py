"""Submit a pybamm.Simulation to Ionworks as data and return its lazy solution."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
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
    if not isinstance(initial_soc, Number) or isinstance(initial_soc, bool):
        raise NotImplementedError(
            f"{translate._POC_LIMIT} a numeric initial_soc (a fraction between 0 "
            f"and 1); got {initial_soc!r}."
        )
    translate.validate_model_events(simulation._unprocessed_model)
    settings = translate.simulation_settings(simulation, solver)
    _check_pybamm_version(client)
    parameter_values = translate.apply_inputs(
        simulation._unprocessed_parameter_values, inputs
    )
    experiment = getattr(simulation, "experiment", None)
    period = translate.experiment_period(experiment)

    # Stored with its input parameters; the inputs travel as design parameters.
    parameters = translate.parameters_json(simulation._unprocessed_parameter_values)
    protocol = translate.protocol_text(experiment, t_eval, parameter_values)
    project_id = cast(str, resolve_project_id(client, project_id))
    model = simulation._unprocessed_model
    model_id = _model_id(client, model, project_id)
    payload: dict[str, Any] = {
        "parameterized_model": {
            "model_id": model_id,
            "parameters": parameters,
            "name": _parameterized_model_name(
                type(model).__name__, model_id, parameters
            ),
        },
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
    if settings:
        payload["simulation_settings"] = settings
    if simulation._output_variables:
        payload["extra_variables"] = list(simulation._output_variables)

    response = client.simulation.protocol(payload)
    return RemoteSolution(
        client,
        response.simulation_id,
        period=period,
        timeout=timeout,
        poll_interval=poll_interval,
    )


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
