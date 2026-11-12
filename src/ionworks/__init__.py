"""The Ionworks Python package.

``import ionworks as iw`` loads none of the subpackages; each loads on first
attribute access (``iw.api.Client()``, ``iw.data.DataLoader``, ``iw.pipeline``,
``iw.util``, ``iw.pybamm``), so a bare import stays light and does not pull in PyBaMM.
"""

import importlib as _importlib
from importlib.metadata import PackageNotFoundError as _PackageNotFoundError
from importlib.metadata import distribution as _distribution
from importlib.metadata import version as _version

# ionworks-api installs the same ``ionworks/`` directory, so whichever was installed
# last owns these files and an install or uninstall of one deletes the other's.
try:
    _distribution("ionworks-api")
except _PackageNotFoundError:
    pass
else:
    raise ImportError(
        "ionworks and ionworks-api both install the 'ionworks' package and cannot "
        "share an environment. Use a fresh environment, or run: pip uninstall "
        "ionworks-api ionworksdata && pip install --force-reinstall ionworks"
    )

__version__ = _version("ionworks")

__all__ = ["api", "data", "pipeline", "pybamm", "util"]


def __getattr__(name):
    if name in __all__:
        return _importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
