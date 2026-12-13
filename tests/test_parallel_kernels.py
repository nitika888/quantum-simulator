"""Gate kernels on 16 qubits, large enough to use the OpenMP threaded path.

The other tests use at most 6 qubits, which stays below the threading
threshold (2^14 amplitudes in state.cpp), so they never exercise the
parallel loops. Here every gate kernel is checked on 16 qubits, for every
target position and every (control, target) pair.

The full-matrix oracle in qsim_ref can't do 16 qubits (a 65536 x 65536
matrix), so these tests use a second NumPy method: view the state as a
tensor with one axis of length 2 per qubit, and apply the 2x2 matrix along
the target's axis. With qubit 0 as the least significant bit, qubit q is
axis n-1-q of psi.reshape([2] * n).
"""

import numpy as np
import pytest

import qsim
from test_random_circuits import random_unitary

N = 16
TOL = 1e-10


def axis(q: int) -> int:
    return N - 1 - q


def np_apply(psi, u, target, controls=()):
    """u on `target`, only where every control qubit is 1."""
    out = psi.reshape([2] * N).copy()
    index = [slice(None)] * N
    for c in controls:
        index[axis(c)] = 1  # keep only the slice where this control is 1
    sub = out[tuple(index)]  # a view: writing to it writes into `out`
    # Integer indices remove axes, so find the target's axis inside `sub`.
    t_ax = axis(target) - sum(1 for c in controls if axis(c) < axis(target))
    moved = np.moveaxis(sub, t_ax, 0)
    sub[...] = np.moveaxis(np.tensordot(u, moved, axes=1), 0, t_ax)
    return out.reshape(-1)


def np_swap(psi, a, b):
    return psi.reshape([2] * N).swapaxes(axis(a), axis(b)).reshape(-1)


def random_state(seed):
    """A random, entangled, normalized 16-qubit state built from gates."""
    rng = np.random.default_rng(seed)
    s = qsim.State(N)
    for layer in range(2):
        for q in range(N):
            s.apply_1q(q, random_unitary(rng))
        for q in range(layer, N - 1, 2):
            s.cx(q, q + 1)
    for q in range(N):
        s.apply_1q(q, random_unitary(rng))
    psi = s.amplitudes()
    assert np.linalg.norm(psi) == pytest.approx(1, abs=1e-12)
    return s, psi


def test_oracle_self_check_against_full_matrix_on_small_example():
    # Check np_apply's axis bookkeeping by hand, without qsim: on |q0 = 1>,
    # an X on qubit 15 controlled by qubit 0 must set bit 15 as well.
    psi = np.zeros(2**N, dtype=complex)
    psi[0b1] = 1  # qubit 0 = 1
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    out = np_apply(psi, x, target=15, controls=(0,))
    assert out[0b1000_0000_0000_0001] == 1


def test_build_reports_threads():
    info = qsim._build_info()
    # Not a failure if OpenMP is off; this just documents what ran.
    print(f"\n_build_info: {info}")
    assert info["threads"] >= 1


@pytest.mark.parametrize("target", range(N))
def test_apply_1q_every_target(target):
    sim, psi = random_state(seed=target)
    u = random_unitary(np.random.default_rng(100 + target))
    sim.apply_1q(target, u)
    np.testing.assert_allclose(sim.amplitudes(), np_apply(psi, u, target), atol=TOL)


def test_named_1q_gates_every_target():
    sim, psi = random_state(seed=1)
    mats = {
        "h": np.array([[1, 1], [1, -1]]) / np.sqrt(2),
        "x": np.array([[0, 1], [1, 0]]),
        "y": np.array([[0, -1j], [1j, 0]]),
        "z": np.array([[1, 0], [0, -1]]),
        "s": np.array([[1, 0], [0, 1j]]),
        "t": np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]]),
    }
    for q in range(N):
        for name, m in mats.items():
            getattr(sim, name)(q)
            psi = np_apply(psi, m.astype(complex), q)
        np.testing.assert_allclose(sim.amplitudes(), psi, atol=TOL)


def test_controlled_every_control_target_pair():
    sim, psi = random_state(seed=2)
    rng = np.random.default_rng(2)
    for c in range(N):
        for t in range(N):
            if c == t:
                continue
            u = random_unitary(rng)
            sim.apply_controlled_1q(c, t, u)
            psi = np_apply(psi, u, t, controls=(c,))
        # compare once per control row: 15 kernels each, 240 in total
        np.testing.assert_allclose(sim.amplitudes(), psi, atol=TOL)


@pytest.mark.parametrize("seed", range(8))
def test_multi_controlled_random_controls(seed):
    rng = np.random.default_rng(seed)
    sim, psi = random_state(seed=50 + seed)
    for _ in range(N):
        k = int(rng.integers(2, 6))
        picked = [int(v) for v in rng.choice(N, size=k + 1, replace=False)]
        controls, target = picked[:-1], picked[-1]
        u = random_unitary(rng)
        sim.apply_multi_controlled_1q(controls, target, u)
        psi = np_apply(psi, u, target, controls)
    np.testing.assert_allclose(sim.amplitudes(), psi, atol=TOL)


def test_swap_every_pair():
    sim, psi = random_state(seed=3)
    for a in range(N):
        for b in range(a + 1, N):
            sim.swap(a, b)
            psi = np_swap(psi, a, b)
        np.testing.assert_allclose(sim.amplitudes(), psi, atol=TOL)
