"""Where remote solves are sent: the Ionworks client and project."""

from dataclasses import dataclass
import os
import sys
from typing import Any, Literal
import uuid

from ..api._project_id import resolve_env_project_id
from ..api.errors import IonworksError
from ..api.models import create_or_get


@dataclass
class Settings:
    """Connection and polling settings used by every remote solve."""

    #: An ``ionworks.api.Client`` client; built from environment variables on first
    #: use when not configured explicitly.
    client: Any | None = None
    #: Project the simulations are created in.
    project_id: str | None = None
    #: Seconds a read waits for a simulation or variable evaluation to finish.
    timeout: float = 600
    #: Seconds between status polls.
    poll_interval: float = 2
    #: Solve locally with pybamm instead of on Ionworks. None defers to the
    #: ``IONWORKS_PYBAMM_LOCAL`` environment variable.
    local: bool | None = None
    #: Solve again instead of reusing an identical earlier run in the project.
    force_rerun: bool = False
    #: Print run links at submission and a line when a read starts waiting.
    verbose: bool = True
    #: Study every run is added to, by name or id; None adds runs to no study.
    study: str | None = None
    #: Store each run's output variables instead of its solver states.
    outputs_only: bool = True


_settings = Settings()
#: Resolved study ids, by API URL, project and the ``study`` they were resolved from.
_study_ids: dict[tuple[str, str, str], str] = {}


def configure(
    client: Any | None = None,
    project_id: str | None = None,
    timeout: float | None = None,
    poll_interval: float | None = None,
    local: bool | None = None,
    force_rerun: bool | None = None,
    verbose: bool | None = None,
    study: str | Literal[False] | None = None,
    outputs_only: bool | None = None,
) -> None:
    """Set the client, project, polling, rerun, storage or study for remote solves.

    Anything not passed keeps its current value. Without calling this, the client is
    built from ``IONWORKS_API_KEY`` / ``IONWORKS_API_URL`` and the project is read
    from ``IONWORKS_PROJECT_ID``.

    Parameters
    ----------
    client : ionworks.api.Client, optional
        Client to submit simulations with.
    project_id : str, optional
        Project to create simulations in.
    timeout : float, optional
        Seconds a read of a solution waits for its run, or for a variable's
        evaluation, before raising ``TimeoutError``. The run keeps going on Ionworks,
        and reading again waits again. Defaults to 600.
    poll_interval : float, optional
        Seconds between status polls. Defaults to 2.
    local : bool, optional
        Solve with pybamm on this machine instead of on Ionworks, so a script can
        switch without changing its import. Overrides ``IONWORKS_PYBAMM_LOCAL``.
    force_rerun : bool, optional
        Solve again even when an identical run already exists in the project, instead
        of reusing its result. The earlier simulation is restarted under the same id,
        and its stored result is cleared until the new run finishes. Stays in effect
        for every later solve until set back to False. Defaults to False.
    verbose : bool, optional
        Print each run's web-app link when it is submitted (the first ten of a
        sweep), and a line when a read starts waiting for a run. Each solution's
        ``url`` has its link either way. Defaults to True.
    study : str or False, optional
        Study to add every later run to, so a sweep or a session's runs are grouped
        in the web app: a study name, created in the project if it has none by that
        name, or a study id. Pass False to stop adding runs to a study. A run that
        reuses an identical earlier one is added too, under the earlier run's id, and
        stays in any study it was already in.
    outputs_only : bool, optional
        As in ``ionworks.api.SimulationClient.submit``. Defaults to True.
    """
    if client is not None:
        _settings.client = client
    if project_id is not None:
        _settings.project_id = project_id
    if timeout is not None:
        _settings.timeout = timeout
    if poll_interval is not None:
        _settings.poll_interval = poll_interval
    if local is not None:
        _settings.local = local
    if force_rerun is not None:
        _settings.force_rerun = force_rerun
    if verbose is not None:
        _settings.verbose = verbose
    if study is False:
        _settings.study = None
    elif study is not None:
        if not isinstance(study, str) or not study.strip():
            raise ValueError(
                f"study must be a study name or id, or False; got {study!r}."
            )
        _settings.study = study.strip()
    if outputs_only is not None:
        _settings.outputs_only = outputs_only


def get_client() -> Any:
    """Return the configured client, building one from the environment if needed.

    With no credential anywhere, this runs the same browser login as ``ionworks
    login`` first, so a first remote solve signs the user in (or up) instead of
    failing. CI, and machines that can neither open a browser nor ask at a terminal,
    still fail fast.
    """
    if _settings.client is None:
        from ..api import Client, NoCredentialsFoundError
        from ..api.browser_login import can_log_in_unprompted, login

        try:
            _settings.client = Client()
        except NoCredentialsFoundError:
            if not can_log_in_unprompted():
                raise
            print(
                "ionworks.pybamm solves on Ionworks, which needs an account. "
                "Signing you in through your browser (set IONWORKS_PYBAMM_LOCAL=1 "
                "to solve on this machine instead).",
                file=sys.stderr,
            )
            login()
            _settings.client = Client()
    return _settings.client


def get_project_id() -> str:
    """Return the project simulations are created in.

    Raises
    ------
    RuntimeError
        If no project was configured and ``IONWORKS_PROJECT_ID`` is unset.
    """
    # The env var is read on every solve, not just when the client is built, so a
    # notebook can switch projects mid-session. The login's project comes last.
    project_id = (
        _settings.project_id or resolve_env_project_id() or get_client().project_id
    )
    if not project_id:
        raise RuntimeError(
            "No Ionworks project to run simulations in. Run `ionworks login` to pick "
            "one, set IONWORKS_PROJECT_ID, or call "
            "ionworks.pybamm.configure(project_id=...)."
        )
    return project_id


def get_study_id(project_id: str) -> str | None:
    """Return the id of the configured study in ``project_id``, or None.

    A name is looked up in the project and the study created if it has none by that
    name; an id must name a study in the project. Each is resolved once per server
    and project.

    Raises
    ------
    ValueError
        If the configured study is an id that names no study in the project.
    """
    study = _settings.study
    if study is None:
        return None
    client = get_client()
    key = (str(getattr(client, "api_url", "")), project_id, study)
    if key not in _study_ids:
        _study_ids[key] = _resolve_study(client.study, project_id, study)
    return _study_ids[key]


def _resolve_study(studies: Any, project_id: str, study: str) -> str:
    """Return the id of ``study``, a name or an id, in ``project_id``."""
    try:
        uuid.UUID(study)
    except ValueError:
        return create_or_get(
            create=lambda: studies.create({"name": study}, project_id=project_id),
            get_by_id=lambda study_id: studies.get(study_id, project_id=project_id),
            find_by_name=lambda name: next(
                iter(studies.list(project_id=project_id, name_exact=name)), None
            ),
            name=study,
            resource_label="Study",
        ).id
    try:
        return studies.get(study, project_id=project_id).id
    except IonworksError as error:
        if error.status_code != 404:
            raise
    raise ValueError(
        f"No study with id {study} in project {project_id}. Pass a study name to "
        "create one, or an id from client.study.list()."
    )


def is_local() -> bool:
    """Return whether solves run locally with pybamm."""
    if _settings.local is not None:
        return _settings.local
    return os.environ.get("IONWORKS_PYBAMM_LOCAL", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }


def get_settings() -> Settings:
    """Return the live settings object."""
    return _settings
