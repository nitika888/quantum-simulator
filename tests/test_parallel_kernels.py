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

import json
import os
import statistics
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
# on k threads shows CPU / wall well above 1; on one thread it is about 1.
# The check runs in a fresh process so OMP_NUM_THREADS and KMP_BLOCKTIME
# (idle threads go to sleep at once instead of spinning and burning CPU) take
# effect. Each kernel is timed at N qubits (threaded) and N-1 qubits (below
# the threshold, so single-threaded), and the N-1 case shows the measurement
# can tell the two apart.
#
# At the threshold one threaded call is only ~25-50 us of work, so a single
# timing sample is easily spoiled by a shared CI machine pausing the process
# (one CI sample of a single-threaded loop measured 0.90). So each case is
# timed SAMPLES times after one warm-up, and:
#   - threaded (N qubits): the BEST sample must exceed MIN_RATIO. Noise only
#     lowers CPU / wall (stolen time); nothing can fake parallel CPU time, so
#     the best sample is the most faithful one.
#   - below threshold (N-1): the MEDIAN must stay under MAX_BELOW_RATIO. Not the
#     max, which one odd sample could push up, and not the min, which would
#     make "threads are NOT used" too easy to pass.

SAMPLES = 9    # kept samples per kernel and size, after one warm-up call and
               # one discarded settle sample
REPS = 400     # kernel calls per sample: ~10-20 ms locally, about 10^4 times
               # the 1 us resolution of time.process_time
THREADS = min(4, os.cpu_count() or 1)
# Default 1.8. CI sets 1.3 for the 2-CPU Ubuntu runner only, where the most
# a 2-thread loop can show is 2.0. An empty value means "use the default".
MIN_RATIO = float(os.environ.get("QSIM_MIN_THREAD_RATIO") or "1.8")
MAX_BELOW_RATIO = 1.3
# If set, the probe report is also written to this file, so CI can print it
# even though pytest hides print() output of passing tests.
REPORT_PATH = os.environ.get("QSIM_PROBE_REPORT")

PROBE = r"""
import json, sys, time
sys.path.insert(0, sys.argv[1])
import qsim

n, samples, reps = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])

KERNELS = {
    "apply_1q (h)": lambda s: s.h(5),
    "multi_controlled (cx)": lambda s: s.cx(3, 9),
    "swap": lambda s: s.swap(2, 11),
}

def ratio_samples(n_qubits, kernel):
    s = qsim.State(n_qubits)
    s.h(0)
    kernel(s)  # one warm-up call: starts the thread pool

    def one_sample():
        w0, c0 = time.perf_counter(), time.process_time()
        for _ in range(reps):
            kernel(s)
        return (time.process_time() - c0) / (time.perf_counter() - w0)

    # Discard the first sample: helper threads still winding down from the
    # previous case can add CPU time to it (seen in CI as 1.15-1.47 for a
    # single-threaded loop), which would inflate a "best" or a control.
    one_sample()
    return [one_sample() for _ in range(samples)]

print(json.dumps({name: {"threaded": ratio_samples(n, k), "below": ratio_samples(n - 1, k)}
                  for name, k in KERNELS.items()}))
"""


@pytest.mark.skipif(not qsim._build_info()["openmp"], reason="built without OpenMP")
@pytest.mark.skipif((os.cpu_count() or 1) < 2,
                    reason="needs at least 2 CPUs to see threads in CPU time")
def test_each_parallel_loop_uses_threads():
    python_dir = str(Path(qsim.__file__).resolve().parent)
    env = dict(os.environ, OMP_NUM_THREADS=str(THREADS), KMP_BLOCKTIME="0")
    out = subprocess.run(
        [sys.executable, "-c", PROBE, python_dir, str(N), str(SAMPLES), str(REPS)],
        env=env, capture_output=True, text=True, check=True,
    )
    ratios = json.loads(out.stdout)

    fmt = lambda xs: " ".join(f"{x:.2f}" for x in xs)
    lines = [
        f"CPU time / wall time: {THREADS} threads (os.cpu_count()={os.cpu_count()}), "
        f"{SAMPLES} samples x {REPS} calls (+1 discarded); need best > {MIN_RATIO} "
        f"at {N} qubits, median < {MAX_BELOW_RATIO} at {N - 1}"
    ]
    for name, r in ratios.items():
        lines += [
            f"  {name:<22} {N}q best {max(r['threaded']):.2f}   "
            f"{N - 1}q median {statistics.median(r['below']):.2f}",
            f"      {N}q samples: {fmt(r['threaded'])}",
            f"      {N - 1}q samples: {fmt(r['below'])}",
        ]
    report = "\n".join(lines)
    print("\n" + report)
    if REPORT_PATH:  # written before the asserts, so a failing run is reported too
        Path(REPORT_PATH).write_text(report + "\n")

    for name, r in ratios.items():
        best = max(r["threaded"])
        assert best > MIN_RATIO, (
            f"{name}: no sign of threads at {N} qubits: best {best:.2f} <= {MIN_RATIO}; "
            f"samples {fmt(r['threaded'])}")
        below = statistics.median(r["below"])
        assert below < MAX_BELOW_RATIO, (
            f"{name}: threads used below the threshold at {N - 1} qubits: median "
            f"{below:.2f} >= {MAX_BELOW_RATIO}; samples {fmt(r['below'])}")
