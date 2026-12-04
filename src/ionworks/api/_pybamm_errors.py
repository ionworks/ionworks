"""The error a remote pybamm solve raises when its solver failed.

The class subclasses ``pybamm.SolverError``, so it is built on first use: importing
the client does not import pybamm.
"""

from functools import cache
import threading
from typing import Any

from .errors import IonworksError

_build_lock = threading.Lock()


def remote_solver_error() -> type[IonworksError]:
    """Return the ``RemoteSolverError`` class, building it once on the first call."""
    # Without the lock, concurrent first reads could each build a distinct class.
    with _build_lock:
        return _build()


@cache
def _build() -> type[IonworksError]:
    import pybamm

    class RemoteSolverError(IonworksError, pybamm.SolverError):
        """A remote solve whose solver could not solve the model, raised on first read.

        A ``pybamm.SolverError``, so ``except pybamm.SolverError`` catches a remote
        failure as it does a local one, and an ``IonworksError`` with the
        ``"JOB_FAILED"`` ``data`` that ``wait_for_completion`` raises. Printed, it
        shows the server's message, then the run's link.
        """

        def __str__(self) -> str:
            text = super().__str__()
            return text if self.url is None else f"{text}\nSee {self.url}"

        @property
        def simulation_id(self) -> str | None:
            """Id of the failed simulation."""
            return self._detail.get("simulation_id")

        @property
        def url(self) -> str | None:
            """The run's page in the web app, or None if the server gave none."""
            return self._detail.get("url")

        @property
        def _detail(self) -> dict[str, Any]:
            return (self.data or {}).get("detail") or {}

    # Named as this module's attribute, so pickle finds it through ``__getattr__``.
    RemoteSolverError.__qualname__ = "RemoteSolverError"
    return RemoteSolverError


def __getattr__(name: str) -> Any:
    if name == "RemoteSolverError":
        return remote_solver_error()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
