"""CUDA-Q kernels and target selection, imported only when CUDA-Q is used.

Checked on CUDA-Q 0.17.0: get_state puts qubit 0 in the least significant bit, as qsim does;
qpp-cpu is fp64 only; uccsd assumes interleaved spin orbitals and has 3 parameters for H2/STO-3G.
"""

from __future__ import annotations

from collections.abc import Sequence

import cudaq
import numpy as np

Op = tuple[str, tuple[int, ...], tuple[float, ...]]  # (gate, qubits, params)

_PRECISION = {"fp64": cudaq.SimulationPrecision.fp64, "fp32": cudaq.SimulationPrecision.fp32}


@cudaq.kernel
def ghz(n: int):
    """H on qubit 0, then a CNOT chain 0->1->...->n-1."""
    q = cudaq.qvector(n)
    h(q[0])  # noqa: F821  (CUDA-Q kernel builtins)
    for i in range(n - 1):
        x.ctrl(q[i], q[i + 1])  # noqa: F821


@cudaq.kernel
def uccsd_ansatz(thetas: list[float], n_qubits: int, n_electrons: int):
    """Hartree-Fock (lowest n_electrons spin orbitals filled), then CUDA-Q's UCCSD."""
    q = cudaq.qvector(n_qubits)
    for i in range(n_electrons):
        x(q[i])  # noqa: F821
    cudaq.kernels.uccsd(q, thetas, n_electrons, n_qubits)


def gpu_target_available() -> bool:
    return cudaq.has_target("nvidia") and cudaq.num_available_gpus() > 0


def set_target(device: str, precision: str = "fp64") -> str:
    """Select qpp-cpu or nvidia and return its name; raise if CUDA-Q reports another precision,
    so a silent fp32 fallback can't enter an fp64 column."""
    if device == "cpu":
        if precision != "fp64":
            raise ValueError("qpp-cpu only simulates in fp64")
        cudaq.set_target("qpp-cpu")
    elif device == "gpu":
        if not gpu_target_available():
            raise RuntimeError("CUDA-Q 'nvidia' target or an NVIDIA GPU is not available")
        cudaq.set_target("nvidia", option=precision)
    else:
        raise ValueError(f"unknown device {device!r}")
    target = cudaq.get_target()
    if target.get_precision() != _PRECISION[precision]:
        raise RuntimeError(f"asked for {precision} on {target.name}, got {target.get_precision()}")
    return target.name


def kernel_from_ops(n_qubits: int, ops: Sequence[Op]):
    """Build a CUDA-Q kernel from the same op list the own simulator uses."""
    kernel = cudaq.make_kernel()
    q = kernel.qalloc(n_qubits)
    for gate, qubits, params in ops:
        targets = [q[i] for i in qubits]
        getattr(kernel, gate)(*params, *targets)  # e.g. kernel.ry(0.3, q[1]); kernel.cx(q[0], q[2])
    return kernel


def statevector(kernel, *args) -> np.ndarray:
    """Full statevector as a host NumPy array (copies from the GPU if needed)."""
    return np.array(cudaq.get_state(kernel, *args), copy=True)


def simulate_and_sync(kernel, n_qubits: int, *args):
    """Simulate and return the state; reading one amplitude forces any GPU work
    to finish, so a timer around this call measures the whole simulation."""
    state = cudaq.get_state(kernel, *args)
    state.amplitude([0] * n_qubits)
    return state


def spin_operator(pauli_sum: Sequence[tuple[float, str]]):
    """My Pauli strings (rightmost character = qubit 0) -> cudaq SpinOperator.

    Built from indexed operators, not CUDA-Q word strings, so no string order can go wrong."""
    factories = {"X": cudaq.spin.x, "Y": cudaq.spin.y, "Z": cudaq.spin.z}
    total = None
    for coef, pauli in pauli_sum:
        n = len(pauli)
        term = None
        for pos, ch in enumerate(pauli):
            if ch == "I":
                continue
            factor = factories[ch](n - 1 - pos)
            term = factor if term is None else term * factor
        piece = coef * term if term is not None else coef * cudaq.spin.i(0)
        total = piece if total is None else total + piece
    return total


def observe(kernel, hamiltonian, *args) -> float:
    return float(cudaq.observe(kernel, hamiltonian, *args).expectation())


def uccsd_num_parameters(n_electrons: int, n_qubits: int) -> int:
    return int(cudaq.kernels.uccsd_num_parameters(n_electrons, n_qubits))


def version() -> str:
    return cudaq.__version__
