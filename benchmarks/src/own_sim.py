"""Imports my simulator (`qsim`) and the root H2 VQE without modifying either.

python/h2_vqe.py loads as `phase1_h2_vqe`, so it can't clash with benchmarks/src/h2_vqe.py.
"""

from __future__ import annotations

import importlib.util
import sys
from types import ModuleType

from hardware import REPO_ROOT

PYTHON_DIR = REPO_ROOT / "python"


class OwnSimulatorMissing(ImportError):
    """The C++ module has not been built yet."""


def _ensure_on_path() -> None:
    if str(PYTHON_DIR) not in sys.path:
        sys.path.append(str(PYTHON_DIR))  # append: benchmarks/src keeps priority


def load_qsim() -> ModuleType:
    """Import the compiled `qsim` module, with a build hint if it is missing."""
    _ensure_on_path()
    try:
        import qsim
    except ImportError as exc:
        raise OwnSimulatorMissing(
            f"Could not import the own simulator `qsim` from {PYTHON_DIR}. "
            f"Build it first: `make -C {REPO_ROOT} build` (or `make build` in benchmarks/)."
        ) from exc
    return qsim


def load_phase1_vqe() -> ModuleType:
    """Load `<repo>/python/h2_vqe.py` as module `phase1_h2_vqe` (cached)."""
    name = "phase1_h2_vqe"
    if name in sys.modules:
        return sys.modules[name]
    load_qsim()
    saved_path = list(sys.path)
    spec = importlib.util.spec_from_file_location(name, PYTHON_DIR / "h2_vqe.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        # The root module prepends python/ to sys.path; undo it so h2_vqe stays the local one.
        sys.path[:] = saved_path
    return module


def build_info() -> dict:
    """OpenMP build flag and the number of threads a parallel region really starts."""
    return dict(load_qsim()._build_info())
