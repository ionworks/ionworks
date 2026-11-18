"""PyBaMM, with ``Simulation.solve`` running on Ionworks compute.

Use it in place of pybamm::

    import ionworks.pybamm as pybamm

Everything except :class:`Simulation` and :class:`BatchStudy` (and :func:`configure`)
is pybamm itself.
"""

from typing import Any

import pybamm as _pybamm

from ._batch_study import BatchStudy
from ._config import configure
from ._simulation import Simulation

__all__ = ["BatchStudy", "Simulation", "configure"]


def __getattr__(name: str) -> Any:
    try:
        return getattr(_pybamm, name)
    except AttributeError:
        raise AttributeError(
            f"module 'ionworks.pybamm' has no attribute '{name}'"
        ) from None


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_pybamm)))
