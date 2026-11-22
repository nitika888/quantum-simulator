"""Slow, obviously-correct NumPy reference ("oracle") for the C++ simulator.

It builds the full 2^n x 2^n matrix of every gate with Kronecker products.
That is hopelessly slow for large n, which is the point: it is simple enough
to trust, so the fast C++ kernels get checked against it.

Convention (must match C++): qubit 0 is the least significant bit of the
amplitude index, so the full operator is kron(op_{n-1}, ..., op_1, op_0).
"""

from __future__ import annotations

import numpy as np

I2 = np.eye(2, dtype=complex)
P0 = np.array([[1, 0], [0, 0]], dtype=complex)  # |0><0|
P1 = np.array([[0, 0], [0, 1]], dtype=complex)  # |1><1|

H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
S = np.array([[1, 0], [0, 1j]], dtype=complex)
T = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)


def _kron_all(mats: list[np.ndarray]) -> np.ndarray:
    """mats[q] acts on qubit q; qubit n-1 ends up as the leftmost factor."""
    full = np.array([[1]], dtype=complex)
    for m in reversed(mats):
        full = np.kron(full, m)
    return full


def zero_state(n: int) -> np.ndarray:
    psi = np.zeros(2**n, dtype=complex)
    psi[0] = 1.0
    return psi


def gate_1q(n: int, target: int, u: np.ndarray) -> np.ndarray:
    """Full 2^n x 2^n matrix of u acting on `target`."""
    mats = [I2] * n
    mats[target] = u
    return _kron_all(mats)


def gate_controlled_1q(n: int, control: int, target: int, u: np.ndarray) -> np.ndarray:
    """Full matrix of u on `target`, applied only where `control` is 1."""
    if control == target:
        raise ValueError("control and target must differ")
    off = [I2] * n
    off[control] = P0
    on = [I2] * n
    on[control] = P1
    on[target] = u
    return _kron_all(off) + _kron_all(on)


def apply_1q(psi: np.ndarray, n: int, target: int, u: np.ndarray) -> np.ndarray:
    return gate_1q(n, target, u) @ psi


def apply_controlled_1q(
    psi: np.ndarray, n: int, control: int, target: int, u: np.ndarray
) -> np.ndarray:
    return gate_controlled_1q(n, control, target, u) @ psi
