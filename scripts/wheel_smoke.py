"""Smoke-test an installed ``ionworks`` wheel. Run as ``python -I wheel_smoke.py``.

Imports nothing from the repository, so it sees only what the wheel ships.
"""

import importlib
from pathlib import Path
import pkgutil
import subprocess
import sys

import ionworks

SUBPACKAGES = ["api", "data", "pipeline", "util"]


def check_every_module_imports():
    for name in SUBPACKAGES:
        pkg = importlib.import_module(f"ionworks.{name}")
        for info in pkgutil.walk_packages(pkg.__path__, f"ionworks.{name}."):
            importlib.import_module(info.name)


def check_lazy_root():
    code = (
        "import sys, ionworks\n"
        "names = ['ionworks.api', 'ionworks.data', 'ionworks.pipeline',\n"
        "         'ionworks.util', 'ionworks.pybamm', 'pybamm']\n"
        "assert [n for n in names if n in sys.modules] == [], 'root is not lazy'\n"
        "from ionworks import api, data, pipeline, util\n"
        "assert not hasattr(ionworks, 'Ionworks')\n"
        "assert hasattr(api, 'Client')\n"
        "from ionworks import *\n"
        "assert {'api', 'data', 'pipeline', 'util'} <= set(globals())\n"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert set(dir(ionworks)) >= set(ionworks.__all__)


def check_versions_match():
    from ionworks import data, pipeline, util

    assert data.__version__ == pipeline.__version__ == util.__version__
    assert util.__version__ == ionworks.__version__


def check_cli():
    script = Path(sys.executable).parent / "ionworks"
    result = subprocess.run(
        [str(script), "skills", "--help"], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def check_pip_check():
    # uv venvs have no pip; `uv pip check` reads the same environment.
    result = subprocess.run(
        ["uv", "pip", "check", "--python", sys.executable],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


if __name__ == "__main__":
    for check in (
        check_every_module_imports,
        check_lazy_root,
        check_versions_match,
        check_cli,
        check_pip_check,
    ):
        check()
        print(f"ok  {check.__name__}")
