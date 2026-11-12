"""Where remote solves are sent: the Ionworks client and project."""

from dataclasses import dataclass
import os
from typing import Any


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


_settings = Settings()


def configure(
    client: Any | None = None,
    project_id: str | None = None,
    timeout: float | None = None,
    poll_interval: float | None = None,
    local: bool | None = None,
) -> None:
    """Set the client, project, or polling behaviour for remote solves.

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


def get_client() -> Any:
    """Return the configured client, building one from the environment if needed."""
    if _settings.client is None:
        from ..api import Client

        _settings.client = Client()
    return _settings.client


def get_project_id() -> str:
    """Return the project simulations are created in.

    Raises
    ------
    RuntimeError
        If no project was configured and ``IONWORKS_PROJECT_ID`` is unset.
    """
    project_id = _settings.project_id or os.environ.get("IONWORKS_PROJECT_ID")
    if not project_id:
        raise RuntimeError(
            "No Ionworks project to run simulations in. Set IONWORKS_PROJECT_ID or "
            "call ionworks.pybamm.configure(project_id=...)."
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
