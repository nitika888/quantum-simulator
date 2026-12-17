"""Shared fixtures: which backends this machine can run."""

from __future__ import annotations

import pytest

import ghz_benchmark as g


@pytest.fixture(scope="session")
def backends() -> list[g.Backend]:
    """Every fp64 statevector backend available here (GPU only with an NVIDIA GPU)."""
    return [b for b in g.available_backends(log=lambda _msg: None) if b.precision == "fp64"]


def pytest_report_header(config) -> str:
    names = [b.key for b in g.available_backends(log=lambda _msg: None)]
    gpu = "yes" if "cudaq-gpu" in names else "no (GPU tests skipped)"
    return f"benchmark backends: {', '.join(names)}; NVIDIA GPU: {gpu}"
