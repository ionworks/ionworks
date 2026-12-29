"""Submit a pybamm.Simulation to Ionworks as data and return its lazy solution."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
from numbers import Number
import threading
import time
from typing import TYPE_CHECKING, Any, cast
import warnings

from . import _pybamm_translate as translate, _pybamm_ucp as ucp
from ._project_id import resolve_project_id
from ._pybamm_models import resolve_custom_model_id, resolve_model_id
from .errors import IonworksError
from .pybamm_solution import _PACKAGE_DIR, ESOH_INPUTS, RemoteSolution, link
from .simulation import _RUNNING_STATUSES, _parse_parameters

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
    study_id: str | None = None,
    force_rerun: bool = False,
    outputs_only: bool = True,
    timeout: float = 600,
    poll_interval: float = 2,
) -> RemoteSolution:
    """Run a ``pybamm.Simulation`` on Ionworks; see ``SimulationClient.submit``."""
    run = Run(
        simulation=simulation,
        t_eval=t_eval,
        initial_soc=initial_soc,
        inputs=inputs,
        solver=solver,
        calc_esoh=calc_esoh,
        save_at_cycles=save_at_cycles,
        direction=direction,
        t_interp=t_interp,
    )
    _check_simulation(simulation)
    _check_initial_soc(initial_soc, simulation._unprocessed_model)
    prepared = _prepare(
        client,
        run,
        project_id,
        study_id=study_id,
        force_rerun=force_rerun,
        outputs_only=outputs_only,
    )
    response = client.simulation.protocol(prepared.payload)
    return RemoteSolution(
        client,
        response.simulation_id,
        timeout=timeout,
        poll_interval=poll_interval,
        project_id=project_id,
        **prepared.solution,
    )


def submit_batch(
    client: Any,
    runs: Sequence[Run],
    *,
    project_id: str | None = None,
    study_id: str | None = None,
    force_rerun: bool = False,
    outputs_only: bool = True,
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
    for simulation in {id(r.simulation): r.simulation for r in runs}.values():
        _check_simulation(simulation)
    for run in runs:
        _check_initial_soc(run.initial_soc, run.simulation._unprocessed_model)
    project_id = cast(str, resolve_project_id(client, project_id))
    # A sweep repeats one simulation: resolve its model and parameters once.
    distinct = {_part_key(r): r for r in runs}
    with ThreadPoolExecutor(max_workers=min(8, len(runs))) as pool:
        parts = dict(
            zip(
                distinct,
                pool.map(
                    lambda r: _model_part(client, r, project_id),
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
                    parts[_part_key(r)],
                    study_id=study_id,
                    force_rerun=force_rerun,
                    outputs_only=outputs_only,
                ),
                runs,
            )
        )

    groups: dict[str, list[int]] = {}
    for index, item in enumerate(prepared):
        key = json.dumps(_shared_config(item.payload), sort_keys=True, default=str)
        groups.setdefault(key, []).append(index)

    # Groups sent at once would each create a new protocol at once, and all but one
    # lose the race for its name: save each protocol before sending any group.
    templates: dict[str, str] = {}
    requests = []
    for indices in groups.values():
        conditions = [
            {key: prepared[i].payload.get(key, {}) for key in _PER_RUN_KEYS}
            for i in indices
        ]
        config = _shared_config(prepared[indices[0]].payload)
        parse = (
            config.pop("protocol_experiment"),
            _parse_parameters({}, [c["experiment_parameters"] for c in conditions]),
            project_id,
        )
        key = json.dumps(parse, sort_keys=True, default=str)
        if key not in templates:
            templates[key] = client.simulation._parse_to_template(*parse)
        requests.append(
            (indices, {**config, "protocol_id": templates[key]}, conditions)
        )

    with ThreadPoolExecutor(max_workers=min(8, len(requests))) as pool:
        futures = [
            pool.submit(
                _submit_within_limit,
                client,
                config,
                conditions,
                timeout=timeout,
                poll_interval=poll_interval,
            )
            for _, config, conditions in requests
        ]
    simulation_ids: list[str | None] = [None] * len(runs)
    failure: Exception | None = None
    for (indices, _, _), future in zip(requests, futures, strict=True):
        try:
            ids = future.result()
        except Exception as error:
            failure = failure or error
            ids = getattr(error, "simulation_ids", [])
        # A failed group's ids are the runs it sent before failing, in order.
        for index, simulation_id in zip(indices, ids, strict=False):
            simulation_ids[index] = simulation_id
    solutions = [
        None
        if simulation_id is None
        else RemoteSolution(
            client,
            simulation_id,
            timeout=timeout,
            poll_interval=poll_interval,
            project_id=project_id,
            **item.solution,
        )
        for simulation_id, item in zip(simulation_ids, prepared, strict=True)
    ]
    submitted = [s for s in solutions if s is not None]
    link(submitted)
    if failure is not None:
        # Runs other groups sent still run and are billed: hand them back.
        failure.solutions = solutions  # type: ignore[attr-defined]
        failure.simulation_ids = [s.simulation_id for s in submitted]  # type: ignore[attr-defined]
        if submitted:
            failure.add_note(
                f"{len(submitted)} of the {len(runs)} runs were submitted before this "
                f"error and are in the project, in the error's `solutions`: "
                f"{', '.join(failure.simulation_ids)}"
            )
        raise failure
    return submitted


def _shared_config(payload: dict[str, Any]) -> dict[str, Any]:
    """The part of a run's config that runs must share to go in one batch request."""
    return {k: v for k, v in payload.items() if k not in _PER_RUN_KEYS}


def _part_key(run: Run) -> tuple[int, int, int]:
    """What decides a run's ``_ModelPart``: runs with equal keys share one."""
    return id(run.simulation), id(run.solver), id(_run_values(run))


def _model_part(client: Any, run: Run, project_id: str) -> _ModelPart:
    """Resolve a run's model, parameter set and numerics, refusing what cannot run."""
    simulation = run.simulation
    model = simulation._unprocessed_model
    structure = translate.model_structure(model)
    config = translate.model_config(model, structure)
    if config is None:
        model = translate.carrying_discretisation(model, simulation)
    settings = translate.simulation_settings(simulation, run.solver, model)
    _check_pybamm_version(client)
    # Stored with its input parameters; the inputs travel as design parameters.
    parameters = translate.parameters_json(_run_values(run))
    model_id = _model_id(client, model, project_id, structure, config)
    return _ModelPart(
        {
            "model_id": model_id,
            "parameters": parameters,
            "name": _parameterized_model_name(
                type(model).__name__, model_id, parameters
            ),
            # Saved for this solve, not by the user: the app lists it only on request.
            "is_autogenerated": True,
        },
        settings,
    )


def _check_simulation(simulation: pybamm.Simulation) -> None:
    """Refuse what a simulation would do differently on Ionworks, before any upload.

    Raises
    ------
    NotImplementedError
        If the model's family does not run on Ionworks (see
        ``_pybamm_translate.check_model_family``), its mesh cannot be sent (see
        ``_pybamm_translate.check_serialisable_submeshes``), or an experiment step
        cannot run as described (see ``_pybamm_ucp.check_steps``).
    """
    experiment = getattr(simulation, "experiment", None)
    model = simulation._unprocessed_model
    translate.check_model_family(model)
    if experiment is not None:
        ucp.check_steps(experiment)
    translate.check_serialisable_submeshes(simulation)


def _run_values(run: Run) -> pybamm.ParameterValues:
    """The parameter values a run starts from, as ``pybamm.Simulation.solve`` picks.

    Without ``initial_soc``, pybamm starts where ``set_initial_state``, or an earlier
    local solve, left the simulation, hysteresis states included.
    """
    simulation = run.simulation
    if run.initial_soc is None:
        return simulation._parameter_values
    return simulation._unprocessed_parameter_values


def _check_initial_soc(initial_soc: object, model: pybamm.BaseModel) -> None:
    """Refuse an ``initial_soc`` pybamm would not read, before anything is uploaded.

    Raises
    ------
    NotImplementedError
        If ``initial_soc`` is neither None, a number nor a string, or is given for a
        model pybamm sets no SOC on (see ``_pybamm_translate.sets_soc``).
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
    if initial_soc is not None and not translate.sets_soc(model):
        raise NotImplementedError(
            f"Ionworks cannot set initial_soc on a {type(model).__name__}; "
            "leave initial_soc out to start from the parameter set's own initial state."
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
    study_id: str | None,
    force_rerun: bool,
    outputs_only: bool,
) -> _Prepared:
    """Translate one run into a ``protocol`` config, refusing what cannot run."""
    simulation, t_eval, inputs = run.simulation, run.t_eval, run.inputs
    initial_soc = run.initial_soc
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
    part = part or _model_part(client, run, project_id)
    parameter_values = translate.apply_inputs(_run_values(run), inputs)
    experiment = getattr(simulation, "experiment", None)
    if experiment is None and run.save_at_cycles is not None:
        raise ValueError(
            "'save_at_cycles' option can only be used if simulating an Experiment"
        )
    model = simulation._unprocessed_model
    temperature = translate.temperatures(parameter_values, experiment, model)[0]
    if translate.sets_soc(model) and (initial_soc is None or voltage):
        # The cell starts at the first step's temperature, both locally and on the
        # server, and an MSMR start state depends on it.
        start = parameter_values.copy()
        start.update(
            {"Initial temperature [K]": temperature + 273.15},
        )
        if voltage:  # The server takes an SOC: send the one the voltage sets.
            start = translate.at_voltage(model, start, initial_soc, run.direction)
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
            "name": translate.protocol_name(
                experiment, t_eval, parameter_values, model
            ),
        },
        "experiment_parameters": {"Temperature [°C]": temperature},
        "project_id": project_id,
        "force_rerun": force_rerun,
        "outputs_only": outputs_only,
    }
    if initial_soc is not None:
        payload["experiment_parameters"]["Initial SOC [%]"] = float(initial_soc) * 100
    if experiment is not None:
        # As pybamm's experiment solve, a solver failure after the first step
        # returns what solved before it.
        payload["keep_partial_on_solver_error"] = True
    # pybamm applies direction only when it sets the start state from initial_soc.
    if hysteresis is not None:
        payload["experiment_parameters"]["Initial hysteresis state"] = hysteresis
    if study_id is not None:
        payload["study_id"] = study_id
    if inputs:
        payload["design_parameters"] = {
            name: float(value) for name, value in inputs.items()
        }
    if part.settings:
        payload["simulation_settings"] = part.settings
    esoh_solver = (
        None if experiment is None else _esoh_solver(simulation, run.calc_esoh)
    )
    summarised = outputs_only and experiment is not None
    kept = _kept_variables(
        simulation, run.solver, esoh_solver, outputs_only, summarised
    )
    # Without it stored, the protocol's ambient switches read as steps of pybamm's.
    if translate.switches_ambient(parameter_values, experiment, model):
        kept = list(dict.fromkeys([*kept, ucp.AMBIENT_COLUMN]))
    if kept:
        payload["extra_variables"] = kept
    solution: dict[str, Any] = {
        "experiment": experiment is not None,
        "model": simulation._unprocessed_model,
    }
    if experiment is not None:
        solution["esoh_solver"] = esoh_solver
        solution["inputs"] = dict(inputs or {})
        solution["save_at_cycles"] = run.save_at_cycles
        solution["planned_cycles"] = len(experiment.cycle_lengths)
        solution["step_ends"] = ucp.step_ends(experiment)
        solution["next_starts"] = ucp.next_starts(experiment)
        cells = parameter_values.get(
            "Number of cells connected in series to make a battery", 1
        )
        solution["experiment_limits"] = ucp.experiment_limits(experiment, float(cells))
    return _Prepared(payload, solution)


def _kept_variables(
    simulation: pybamm.Simulation,
    solver: pybamm.BaseSolver | None,
    esoh_solver: Any,
    outputs_only: bool,
    summarised: bool,
) -> list[str]:
    """The variables a run stores beyond the server's defaults.

    The solver's ``output_variables``, as in pybamm, and the ones ``sim.plot()``
    draws. An outputs-only run also keeps the model's default plot variables and each
    electrode's stoichiometry, so the commonly read ones need no second solve. With
    ``summarised`` (an experiment kept outputs-only), also what ``summary_variables``
    reads, so the summary needs no second solve either.
    """
    solver = solver or simulation.solver
    model = simulation._unprocessed_model
    names = [
        *(getattr(solver, "output_variables", None) or []),
        *(simulation._output_variables or []),
    ]
    if outputs_only:
        names += _standard_variables(model)
    if summarised:
        names += model.summary_variables
        if esoh_solver is not None:
            names += [name for name in ESOH_INPUTS if name in model.variables]
    return list(dict.fromkeys(names))


def _standard_variables(model: pybamm.BaseModel) -> list[str]:
    """The model's default plot variables and electrode stoichiometries it defines.

    A variable over both the electrode (x) and its particles (r) is left out: it is a
    full 2D field at every time, by far the largest thing a run could store. Its
    surface, x-averaged and r-averaged forms are one dimension and stay eligible.
    """
    plotted = model.default_quick_plot_variables or []
    candidates = [
        *(
            name
            for entry in plotted
            for name in ([entry] if isinstance(entry, str) else entry)
        ),
        "Negative electrode stoichiometry",
        "Positive electrode stoichiometry",
    ]
    return [
        name
        for name in candidates
        if name in model.variables and not _over_x_and_r(model.variables[name])
    ]


def _over_x_and_r(symbol: pybamm.Symbol) -> bool:
    """Whether ``symbol`` spans an electrode (x) and that electrode's particles (r)."""
    domains = [d for level in symbol.domains.values() for d in level]
    return any("particle" in d for d in domains) and any(
        d.endswith("electrode") for d in domains
    )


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


def _model_id(
    client: Any,
    model: pybamm.BaseModel,
    project_id: str,
    structure: tuple,
    config: dict[str, Any] | None,
) -> str:
    """Return the model id to run, uploading the model itself when ``config`` is
    None; ``structure`` and ``config`` are the model's, from ``_pybamm_translate``."""
    if config is not None:
        return resolve_model_id(client, config, project_id)
    # The server takes default numerics from the class and options, not equations.
    cls = type(model)
    fingerprint = (
        cls.__module__,
        cls.__qualname__,
        structure,
        repr(model.options),
        translate.discretisation_key(model),
    )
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
