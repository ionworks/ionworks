"""PyBaMM, with ``Simulation.solve`` running on Ionworks compute.

Use it in place of pybamm::

    import ionworks.pybamm as pybamm

Everything except :class:`Simulation`, :class:`BatchStudy`, :class:`QuickPlot` and
:func:`dynamic_plot` (and :func:`configure` and :class:`RemoteSolverError`) is pybamm
itself; those take solutions run on Ionworks too.
"""

from typing import Any

import pybamm as _pybamm

from ..api._pybamm_errors import RemoteSolverError
from ._batch_study import BatchStudy
from ._config import configure
from ._plot import QuickPlot, dynamic_plot
from ._simulation import Simulation

__all__ = [
    "BatchStudy",
    "QuickPlot",
    "RemoteSolverError",
    "Simulation",
    "configure",
    "dynamic_plot",
]


def __getattr__(name: str) -> Any:
    try:
        return getattr(_pybamm, name)
    except AttributeError:
        raise AttributeError(
            f"module 'ionworks.pybamm' has no attribute '{name}'"
        ) from None


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_pybamm)))
