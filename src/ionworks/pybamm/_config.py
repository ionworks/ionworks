"""Where remote solves are sent: the Ionworks client and project."""

from dataclasses import dataclass
import os
import sys
from typing import Any

from ..api._project_id import resolve_env_project_id


@dataclass
class Settings:
    """Connection and polling settings used by every remote solve."""

    #: An ``ionworks.api.Client`` client; built from environment variables on first
    #: use when not configured explicitly.
    client: Any | None = None
    #: Project the simulations are created in.
    project_id: str | None = None
    #: Seconds to wait for a simulation or variable evaluation to finish.
    timeout: float = 600
    #: Seconds between status polls.
    poll_interval: float = 2
    #: Solve locally with pybamm instead of on Ionworks. None defers to the
    #: ``IONWORKS_PYBAMM_LOCAL`` environment variable.
    local: bool | None = None
    #: Solve again instead of reusing an identical earlier run in the project.
    force_rerun: bool = False


_settings = Settings()


def configure(
    client: Any | None = None,
    project_id: str | None = None,
    timeout: float | None = None,
    poll_interval: float | None = None,
    local: bool | None = None,
    force_rerun: bool | None = None,
) -> None:
    """Set the client, project, polling or rerun behaviour for remote solves.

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
        Seconds to wait for a simulation or variable evaluation. Defaults to 600.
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
