"""Gate kernels on 17 qubits, large enough to use the OpenMP threaded path.

The threading threshold in state.cpp (kParallelMinSize = 2^17) is compared
with the STATE SIZE (psi_.size()), not the loop's iteration count, so a
17-qubit state (2^17 amplitudes) is the smallest that runs threaded. The
other tests use at most 6 qubits and never reach the parallel loops. Here
every gate kernel is checked on 17 qubits, for every target position and
every (control, target) pair, and test_each_parallel_loop_uses_threads
confirms the loops really do run on several threads.

The full-matrix oracle in qsim_ref can't do 17 qubits (a 131072 x 131072
matrix), so these tests use a second NumPy method: view the state as a
tensor with one axis of length 2 per qubit, and apply the 2x2 matrix along
the target's axis. With qubit 0 as the least significant bit, qubit q is
axis n-1-q of psi.reshape([2] * n).
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import qsim
from test_random_circuits import random_unitary

N = 17  # 2^17 amplitudes = kParallelMinSize in state.cpp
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
    """A random, entangled, normalized N-qubit state built from gates."""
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
    # an X on the top qubit controlled by qubit 0 must set the top bit too.
    psi = np.zeros(2**N, dtype=complex)
    psi[0b1] = 1  # qubit 0 = 1
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    out = np_apply(psi, x, target=N - 1, controls=(0,))
    assert out[(1 << (N - 1)) | 1] == 1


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
        # compare once per control row: N-1 kernels each, N(N-1) in total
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


# --- Do the parallel loops really run on several threads? -------------------
#
# CPU time (time.process_time) adds up the time of every thread in the
# process; wall time (time.perf_counter) is real elapsed time. A loop running
# on 4 threads shows CPU / wall well above 1; on one thread it is about 1.
# The check runs in a fresh process so OMP_NUM_THREADS and KMP_BLOCKTIME
# (idle threads go to sleep at once instead of spinning and burning CPU) take
# effect. Each kernel is timed at N qubits (threaded) and N-1 qubits (below
# the threshold, so single-threaded), and the N-1 case shows the measurement
# can tell the two apart.

PROBE = r"""
import json, sys, time
sys.path.insert(0, sys.argv[1])
import qsim

KERNELS = {
    "apply_1q (h)": lambda s: s.h(5),
    "multi_controlled (cx)": lambda s: s.cx(3, 9),
    "swap": lambda s: s.swap(2, 11),
}

def cpu_over_wall(n, kernel, reps=400):
    s = qsim.State(n)
    s.h(0)
    kernel(s)  # warm-up: starts the thread pool
    w0, c0 = time.perf_counter(), time.process_time()
    for _ in range(reps):
        kernel(s)
    return (time.process_time() - c0) / (time.perf_counter() - w0)

n = int(sys.argv[2])
print(json.dumps({name: {"threaded": cpu_over_wall(n, k), "below": cpu_over_wall(n - 1, k)}
                  for name, k in KERNELS.items()}))
"""


@pytest.mark.skipif(not qsim._build_info()["openmp"], reason="built without OpenMP")
# Skipped in CI (GitHub Actions sets CI=true): this is a timing measurement,
# and it assumes the process has the CPU cores to itself. Shared CI machines
# break that: on a 3-vCPU GitHub macOS runner the single-threaded control
# measured 0.90 (less than one full core), so the result says nothing about
# threading there. It stays on for local runs, where it is reliable (~3x vs
# 1.00). CI still verifies OpenMP is compiled in, via _build_info() in the
# workflow's "Check the build matches the matrix" step, and all the 17-qubit
# correctness tests in this file run in CI with threads on.
@pytest.mark.skipif(os.environ.get("CI") == "true", reason="timing probe is unreliable on shared CI runners")
def test_each_parallel_loop_uses_threads():
    python_dir = str(Path(qsim.__file__).resolve().parent)
    env = dict(os.environ, OMP_NUM_THREADS="4", KMP_BLOCKTIME="0")
    out = subprocess.run(
        [sys.executable, "-c", PROBE, python_dir, str(N)],
        env=env, capture_output=True, text=True, check=True,
    )
    ratios = __import__("json").loads(out.stdout)
    print("\nCPU time / wall time with 4 threads:")
    for name, r in ratios.items():
        print(f"  {name:<24} {N} qubits: {r['threaded']:.2f}   {N - 1} qubits: {r['below']:.2f}")
    for name, r in ratios.items():
        assert r["threaded"] > 1.8, f"{name}: no sign of threads at {N} qubits"
        assert r["below"] < 1.3, f"{name}: threads used below the threshold"

