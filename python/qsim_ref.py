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

# Fixed single-qubit gates
H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
S = np.array([[1, 0], [0, 1j]], dtype=complex)
T = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)


def rx(theta: float) -> np.ndarray:
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)


def ry(theta: float) -> np.ndarray:
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def rz(theta: float) -> np.ndarray:
    return np.array(
        [[np.exp(-0.5j * theta), 0], [0, np.exp(0.5j * theta)]], dtype=complex
    )


def phase(theta: float) -> np.ndarray:
    return np.array([[1, 0], [0, np.exp(1j * theta)]], dtype=complex)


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


def gate_swap(n: int, a: int, b: int) -> np.ndarray:
    """Full matrix of SWAP(a, b) = (I + XX + YY + ZZ) / 2 on qubits a and b.

    Built from Pauli products, independently of any index arithmetic.
    """
    if a == b:
        raise ValueError("swap qubits must differ")
    total = np.zeros((2**n, 2**n), dtype=complex)
    for p in (I2, X, Y, Z):
        mats = [I2] * n
        mats[a] = p
        mats[b] = p
        total += _kron_all(mats)
    return total / 2


def apply_swap(psi: np.ndarray, n: int, a: int, b: int) -> np.ndarray:
    return gate_swap(n, a, b) @ psi


def apply_1q(psi: np.ndarray, n: int, target: int, u: np.ndarray) -> np.ndarray:
    return gate_1q(n, target, u) @ psi


def apply_controlled_1q(
    psi: np.ndarray, n: int, control: int, target: int, u: np.ndarray
) -> np.ndarray:
    return gate_controlled_1q(n, control, target, u) @ psi


def prob_one(psi: np.ndarray, n: int, q: int) -> float:
    """P(qubit q = 1) as <psi| P1_q |psi>, using the full projector matrix."""
    proj = gate_1q(n, q, P1)
    return float(np.real(np.vdot(psi, proj @ psi)))


def collapse(psi: np.ndarray, n: int, q: int, outcome: int) -> np.ndarray:
    """State after measuring qubit q and getting `outcome`: P psi / ||P psi||."""
    proj = gate_1q(n, q, P1 if outcome else P0)
    out = proj @ psi
    return out / np.linalg.norm(out)


def gate_multi_controlled_1q(
    n: int, controls: list[int], target: int, u: np.ndarray
) -> np.ndarray:
    """Full matrix of u on `target`, applied only where all `controls` are 1.

    Written as I + (projector onto controls = 1) x (u - I) on target, which
    changes nothing unless every control is 1.
    """
    if target in controls or len(set(controls)) != len(controls):
        raise ValueError("controls must be distinct and differ from target")
    mats = [I2] * n
    for c in controls:
        mats[c] = P1
    mats[target] = u - I2
    return np.eye(2**n, dtype=complex) + _kron_all(mats)


def apply_multi_controlled_1q(
    psi: np.ndarray, n: int, controls: list[int], target: int, u: np.ndarray
) -> np.ndarray:
    return gate_multi_controlled_1q(n, controls, target, u) @ psi


PAULI = {"I": I2, "X": X, "Y": Y, "Z": Z}


def expectation(psi: np.ndarray, pauli: str) -> float:
    """<psi|P|psi> with P built as a full matrix. Rightmost character = qubit 0."""
    n = len(pauli)
    mats = [PAULI[c] for c in reversed(pauli)]  # mats[q] acts on qubit q
    val = np.vdot(psi, _kron_all(mats) @ psi)
    assert abs(val.imag) < 1e-9, "Pauli expectation must be real"
    return float(val.real)

