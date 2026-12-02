"""Submit a pybamm.Simulation to Ionworks as data and return its lazy solution."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
from numbers import Number
from pathlib import Path
import threading
import time
from typing import TYPE_CHECKING, Any, cast
import warnings

from . import _pybamm_translate as translate
from ._project_id import resolve_project_id
from ._pybamm_models import resolve_custom_model_id, resolve_model_id
from .errors import IonworksError
from .pybamm_solution import RemoteSolution, link
from .simulation import _RUNNING_STATUSES

if TYPE_CHECKING:
    import pybamm

#: The longest wait, in seconds, between retries of a batch refused for room.
_MAX_RETRY_DELAY = 60
#: The server's pybamm version, per API URL, once fetched; None when it reported none.
_server_pybamm_versions: dict[str, str | None] = {}

#: Uploaded model ids, by project and model structure: each ``pybamm.Simulation``
#: copies its model, so keying on the object would never hit.
_custom_models: dict[tuple[str, str], str] = {}
#: One lock per cache key, so runs of one model submitted at once upload it once.
_custom_model_locks: dict[tuple[str, str], threading.Lock] = {}
_custom_model_locks_guard = threading.Lock()


@dataclass(frozen=True, kw_only=True)
class Run:
    """One run of a batch: a simulation and the ``solve`` arguments it runs with."""

    simulation: pybamm.Simulation
    t_eval: Sequence[float] | None = None
    initial_soc: float | str | None = None
    inputs: Mapping[str, float] | None = None
    solver: pybamm.BaseSolver | None = None
    calc_esoh: bool | None = None
    save_at_cycles: int | list[int] | None = None
    direction: str | None = None
    t_interp: Sequence[float] | None = None


@dataclass(frozen=True)
class _Prepared:
    #: The single-run ``protocol`` config.
    payload: dict[str, Any]
    #: How the run's ``RemoteSolution`` reads it, beyond its id.
    solution: dict[str, Any]


@dataclass(frozen=True)
class _ModelPart:
    """What a run takes from its simulation and solver alone, not its inputs."""

    parameterized_model: dict[str, Any]
    settings: dict[str, Any] | None


#: Config keys that differ between runs one batch request can carry; every other key
#: must match for runs to share a request.
_PER_RUN_KEYS = ("experiment_parameters", "design_parameters")
#: Warnings skip these frames, so they point at the caller's code.
_PACKAGE_DIR = str(Path(__file__).parents[1])


def submit(
    client: Any,
    simulation: pybamm.Simulation,
    t_eval: Sequence[float] | None = None,
    *,
    initial_soc: float | str | None = None,
    inputs: Mapping[str, float] | None = None,
    solver: pybamm.BaseSolver | None = None,
    calc_esoh: bool | None = None,
    save_at_cycles: int | list[int] | None = None,
    direction: str | None = None,
    t_interp: Sequence[float] | None = None,
    project_id: str | None = None,
    force_rerun: bool = False,
    timeout: float = 600,
    poll_interval: float = 2,
) -> RemoteSolution:
    """Run a ``pybamm.Simulation`` on Ionworks; see ``SimulationClient.submit``."""
    prepared = _prepare(
        client,
        Run(
            simulation=simulation,
            t_eval=t_eval,
            initial_soc=initial_soc,
            inputs=inputs,
            solver=solver,
            calc_esoh=calc_esoh,
            save_at_cycles=save_at_cycles,
            direction=direction,
            t_interp=t_interp,
        ),
        project_id,
        force_rerun=force_rerun,
    )
    response = client.simulation.protocol(prepared.payload)
    return RemoteSolution(
        client,
        response.simulation_id,
        timeout=timeout,
        poll_interval=poll_interval,
        **prepared.solution,
    )


def submit_batch(
    client: Any,
    runs: Sequence[Run],
    *,
    project_id: str | None = None,
    force_rerun: bool = False,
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
    for run in runs:
        _check_initial_soc(run.initial_soc)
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
                    client,
                    r,
                    project_id,
                    parts[(id(r.simulation), id(r.solver))],
                    force_rerun=force_rerun,
                ),
                runs,
            )
        )

    groups: dict[str, list[int]] = {}
    for index, item in enumerate(prepared):
        key = json.dumps(_shared_config(item.payload), sort_keys=True, default=str)
        groups.setdefault(key, []).append(index)

    def send(indices: list[int]) -> list[str]:
        conditions = [
            {key: prepared[i].payload.get(key, {}) for key in _PER_RUN_KEYS}
            for i in indices
        ]
        return _submit_within_limit(
            client,
            _shared_config(prepared[indices[0]].payload),
            conditions,
            timeout=timeout,
            poll_interval=poll_interval,
        )

    simulation_ids: list[str | None] = [None] * len(runs)
    with ThreadPoolExecutor(max_workers=min(8, len(groups))) as pool:
        for indices, ids in zip(
            groups.values(), pool.map(send, groups.values()), strict=True
        ):
            for index, simulation_id in zip(indices, ids, strict=True):
                simulation_ids[index] = simulation_id
    solutions = [
        RemoteSolution(
            client,
            cast(str, simulation_id),
            timeout=timeout,
            poll_interval=poll_interval,
            **item.solution,
        )
        for simulation_id, item in zip(simulation_ids, prepared, strict=True)
    ]
    link(solutions)
    return solutions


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


def _check_initial_soc(initial_soc: object) -> None:
    """Refuse an ``initial_soc`` pybamm would not read, before anything is uploaded.

    Raises
    ------
    NotImplementedError
        If ``initial_soc`` is neither None, a number nor a string.
    ValueError
        If it is a string that is not a voltage such as ``"4.0 V"``, as in pybamm.
    """
    if isinstance(initial_soc, bool) or not isinstance(
        initial_soc, Number | str | None
    ):
        raise NotImplementedError(
            f"{translate._POC_LIMIT} a numeric initial_soc (a fraction between 0 "
            f"and 1) or a voltage such as '4.0 V'; got {initial_soc!r}."
        )
    if isinstance(initial_soc, str):
        # pybamm reads a string as a voltage: a number followed by "V".
        text = initial_soc.strip()
        try:
            if not text.endswith("V"):
                raise ValueError
            float(text[:-1])
        except ValueError:
            raise ValueError(
                "initial_soc must be a float between 0 and 1, or a voltage as a "
                f"string ending in 'V' such as '4.0 V'; got {initial_soc!r}."
            ) from None


def _prepare(
    client: Any,
    run: Run,
    project_id: str | None,
    part: _ModelPart | None = None,
    *,
    force_rerun: bool,
) -> _Prepared:
    """Translate one run into a ``protocol`` config, refusing what cannot run."""
    simulation, t_eval, inputs = run.simulation, run.t_eval, run.inputs
    initial_soc = run.initial_soc
    _check_initial_soc(initial_soc)
    voltage = isinstance(initial_soc, str)
    # pybamm reads direction only when setting the initial SOC.
    hysteresis = (
        None
        if initial_soc is None
        else translate.initial_hysteresis_state(
            simulation._unprocessed_model, run.direction
        )
    )
    project_id = cast(str, resolve_project_id(client, project_id))
    part = part or _model_part(client, simulation, run.solver, project_id)
    parameter_values = translate.apply_inputs(
        simulation._unprocessed_parameter_values, inputs
    )
    experiment = getattr(simulation, "experiment", None)
    if experiment is None and run.save_at_cycles is not None:
        raise ValueError(
            "'save_at_cycles' option can only be used if simulating an Experiment"
        )
    model = simulation._unprocessed_model
    temperature = translate.temperatures(parameter_values, experiment, model)[0]
    if initial_soc is None or voltage:
        # The cell starts at the first step's temperature, both locally and on the
        # server, and an MSMR start state depends on it.
        start = parameter_values.copy()
        start.update(
            {"Initial temperature [K]": temperature + 273.15},
            check_already_exists=False,
        )
        if voltage:  # The server takes an SOC: send the one the voltage sets.
            start = start.set_initial_state(
                initial_soc, run.direction, model.param, False, model.options
            )
        initial_soc = translate.parameter_set_soc(
            model, start, voltage=run.initial_soc if voltage else None
        )
    protocol = translate.protocol_text(
        experiment, t_eval, parameter_values, model, t_interp=run.t_interp
    )
    payload: dict[str, Any] = {
        "parameterized_model": part.parameterized_model,
        "protocol_experiment": {
            "protocol": protocol,
            "name": translate.protocol_name(experiment, t_eval, parameter_values),
        },
        "experiment_parameters": {
            "Temperature [°C]": temperature,
            "Initial SOC [%]": float(initial_soc) * 100,
        },
        "project_id": project_id,
        "force_rerun": force_rerun,
    }
    # pybamm applies direction only when it sets the start state from initial_soc.
    if hysteresis is not None:
        payload["experiment_parameters"]["Initial hysteresis state"] = hysteresis
    if inputs:
        payload["design_parameters"] = {
            name: float(value) for name, value in inputs.items()
        }
    if part.settings:
        payload["simulation_settings"] = part.settings
    if simulation._output_variables:
        payload["extra_variables"] = list(simulation._output_variables)
    solution: dict[str, Any] = {"experiment": experiment is not None}
    if experiment is not None:
        solution["model"] = simulation._unprocessed_model
        solution["esoh_solver"] = _esoh_solver(simulation, run.calc_esoh)
        solution["inputs"] = dict(inputs or {})
        solution["save_at_cycles"] = run.save_at_cycles
        solution["planned_cycles"] = len(experiment.cycle_lengths)
    return _Prepared(payload, solution)


def _esoh_solver(
    simulation: pybamm.Simulation, calc_esoh: bool | None
) -> pybamm.lithium_ion.ElectrodeSOHSolver | None:
    """Return the eSOH solver ``pybamm.Simulation.solve`` would use, or None."""
    model = simulation._unprocessed_model
    if calc_esoh is None:
        calc_esoh = model.calc_esoh
    elif calc_esoh and not model.calc_esoh:
        warnings.warn(
            "Model is not suitable for calculating eSOH, setting `calc_esoh` to False",
            UserWarning,
            skip_file_prefixes=(_PACKAGE_DIR,),
        )
        calc_esoh = False
    return simulation.get_esoh_solver(calc_esoh, None)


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
    """Refuse to run when local pybamm is not the server's year.month release.

    The model, parameter values and experiment are built with the local pybamm and
    solved with the server's, and only a new release changes how they serialise or
    behave; patches within one are accepted. The server's version is fetched once per
    API URL.

    Raises
    ------
    RuntimeError
        If the installed pybamm is a different release from the server's.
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
    if server is None:
        return
    release = _release(server)
    if release != _release(pybamm.__version__):
        raise RuntimeError(
            f"Ionworks runs pybamm {server}, but pybamm {pybamm.__version__} is "
            f'installed. Install the same release (pip install "pybamm=={release}.*") '
            "so the simulation runs as it would locally."
        )


def _release(version: str) -> str:
    """Return a pybamm version's ``year.month`` release, e.g. ``26.11``."""
    return ".".join(version.split(".")[:2])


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


def _submit_within_limit(
    client: Any,
    config: dict[str, Any],
    conditions: list[dict[str, Any]],
    *,
    timeout: float,
    poll_interval: float,
) -> list[str]:
    """Submit ``conditions`` as one batch, or in groups the account may run at once.

    An account that may run fewer simulations at once than the batch holds is
    refused the whole batch. The refusal names its limit, so the runs go out in
    groups of that size, each once the group before it has finished. A refusal
    while other runs hold the room is retried, waiting twice as long each time.

    Returns
    -------
    list[str]
        The simulation ids, in the order of ``conditions``.

    Raises
    ------
    IonworksError
        If the account can run none at all, or no room frees up within ``timeout``.
        Any error raised after a group went out carries that group's runs, which
        still run and are billed, as ``simulation_ids``.
    """
    ids: list[str] = []
    try:
        return _submit_groups(client, config, conditions, ids, timeout, poll_interval)
    except Exception as error:
        if ids:
            error.simulation_ids = ids  # type: ignore[attr-defined]
            error.add_note(
                f"{len(ids)} of the {len(conditions)} runs were submitted before "
                f"this error and are in the project: {', '.join(ids)}"
            )
        raise


def _submit_groups(
    client: Any,
    config: dict[str, Any],
    conditions: list[dict[str, Any]],
    ids: list[str],
    timeout: float,
    poll_interval: float,
) -> list[str]:
    """Submit ``conditions`` for ``_submit_within_limit``, appending to ``ids``."""
    group = len(conditions)
    waited_since: float | None = None
    delay = poll_interval
    while len(ids) < len(conditions):
        batch = conditions[len(ids) : len(ids) + group]
        try:
            responses = client.simulation.protocol_batch(
                {**config, "conditions": batch}
            )
        except IonworksError as error:
            limit = _concurrency_limit(error)
            if not limit:
                raise
            if limit < len(batch):
                group = limit
                continue
            # The room is taken by runs already going; wait for some to finish.
            waited_since = waited_since or time.monotonic()
            if time.monotonic() - waited_since > timeout:
                raise
            time.sleep(delay)
            delay = min(delay * 2, _MAX_RETRY_DELAY)
            continue
        waited_since = None
        delay = poll_interval
        if len(responses) != len(batch):
            raise RuntimeError(
                f"The batch request for {len(batch)} runs returned "
                f"{len(responses)} simulations."
            )
        ids += [response.simulation_id for response in responses]
        if len(ids) < len(conditions):
            _wait_until_settled(client, ids[-len(batch) :], timeout, poll_interval)
    return ids


def _concurrency_limit(error: IonworksError) -> int | None:
    """The account's limit on simulations at once, if ``error`` is that refusal."""
    detail = (error.data or {}).get("detail")
    if error.status_code != 429 or not isinstance(detail, dict):
        return None
    if detail.get("reason") != "concurrency_limit":
        return None
    return int(detail.get("limit") or 0)


def _wait_until_settled(
    client: Any, simulation_ids: list[str], timeout: float, poll_interval: float
) -> None:
    """Block until none of ``simulation_ids`` is still queued or running."""
    start = time.monotonic()
    while True:
        statuses = client.simulation.get_statuses(simulation_ids)
        if not any(item.get("status") in _RUNNING_STATUSES for item in statuses):
            return
        if time.monotonic() - start > timeout:
            raise TimeoutError(
                f"{len(simulation_ids)} simulations were still running after "
                f"{timeout} s; the rest of the batch waits for them to finish."
            )
        time.sleep(poll_interval)
