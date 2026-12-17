"""GHZ statevector agreement, qubit ordering, and the timing worker's guards."""

import math

import numpy as np
import pytest

import ghz_benchmark as g

TOL = g.STATE_TOL


def ideal_ghz(n: int) -> np.ndarray:
    psi = np.zeros(2**n, dtype=complex)
    psi[0] = psi[-1] = 1 / math.sqrt(2)
    return psi


# --- statevector agreement -------------------------------------------------- #

@pytest.mark.parametrize("n", [2, 3, 5, 8, 10])
def test_ghz_statevector_matches_ideal_on_every_backend(backends, n):
    for b in backends:
        psi = g.statevector(b, n, g.ghz_ops(n))
        assert psi.dtype == np.complex128, b.key
        assert g.max_diff_up_to_global_phase(psi, ideal_ghz(n)) < TOL, b.key


@pytest.mark.parametrize("n", [4, 7])
def test_backends_agree_with_each_other(backends, n):
    if len(backends) < 2:
        pytest.skip("only one backend available")
    for ops in (g.ghz_ops(n), g.asymmetric_ops(n)):
        states = {b.key: g.statevector(b, n, ops) for b in backends}
        first = next(iter(states.values()))
        for key, psi in states.items():
            assert g.max_diff_up_to_global_phase(psi, first) < TOL, key


def test_cross_validate_passes_everywhere(backends):
    checks = g.cross_validate(backends)
    assert checks and all(c.passed for c in checks), [c for c in checks if not c.passed]


# --- qubit ordering --------------------------------------------------------- #

def test_x_on_qubit_0_sets_the_least_significant_bit(backends):
    for b in backends:
        psi = g.statevector(b, 3, [("x", (0,), ())])
        assert np.flatnonzero(np.abs(psi) > 0.5).tolist() == [1], b.key  # |001>, not |100>


@pytest.mark.parametrize("n", [3, 4, 6])
def test_asymmetric_circuit_matches_numpy_oracle(backends, n):
    ref = g.reference_statevector(n, g.asymmetric_ops(n))
    for b in backends:
        assert g.max_diff_up_to_global_phase(g.statevector(b, n, g.asymmetric_ops(n)), ref) < TOL, b.key


@pytest.mark.parametrize("n", [3, 4, 6])
def test_asymmetric_circuit_detects_reversed_qubit_order(n):
    """The check above only means something if reversing the qubits changes the state."""
    psi = g.reference_statevector(n, g.asymmetric_ops(n))
    reversed_order = psi.reshape([2] * n).transpose(list(range(n))[::-1]).reshape(-1)
    assert g.max_diff_up_to_global_phase(reversed_order, psi) > 0.1


def test_ghz_cannot_detect_reversed_qubit_order():
    """Why the asymmetric circuit exists: GHZ is its own bit-reversal."""
    psi = ideal_ghz(5)
    rev = psi.reshape([2] * 5).transpose([4, 3, 2, 1, 0]).reshape(-1)
    assert g.max_diff_up_to_global_phase(rev, psi) < TOL


# --- helpers ---------------------------------------------------------------- #

def test_global_phase_is_ignored_but_real_differences_are_not():
    rng = np.random.default_rng(1)
    a = rng.normal(size=8) + 1j * rng.normal(size=8)
    a /= np.linalg.norm(a)
    assert g.max_diff_up_to_global_phase(np.exp(0.7j) * a, a) < 1e-15
    b = a.copy()
    b[3] *= -1
    assert g.max_diff_up_to_global_phase(b, a) > 1e-3
    assert g.max_diff_up_to_global_phase(a[:4], a) == math.inf


def test_ghz_ops_shape():
    ops = g.ghz_ops(4)
    assert ops[0] == ("h", (0,), ())
    assert [o[1] for o in ops[1:]] == [(0, 1), (1, 2), (2, 3)]


# --- worker guards ---------------------------------------------------------- #

def test_worker_skips_sizes_that_do_not_fit_in_memory():
    rows = list(g.run_worker(g.BACKENDS["own-cpu"], [10, 11], runs=2, warmup=0,
                             time_limit=60, headroom=1e15))
    assert [r.status for r in rows] == ["skipped_memory", "skipped_memory"]
    assert "needs" in rows[0].note


def test_worker_times_small_sizes_and_reports_threads():
    rows = list(g.run_worker(g.BACKENDS["own-cpu"], [10, 11], runs=3, warmup=1, time_limit=60))
    assert [r.status for r in rows] == ["ok", "ok"]
    assert all(r.median_s > 0 and r.std_s >= 0 and r.runs == 3 and r.threads >= 1 for r in rows)


def test_worker_stops_once_the_time_limit_would_be_exceeded():
    rows = list(g.run_worker(g.BACKENDS["own-cpu"], [10, 11, 12], runs=2, warmup=0,
                             time_limit=1e-12))
    assert rows[0].status == "ok"   # nothing to extrapolate from yet
    assert [r.status for r in rows[1:]] == ["skipped_time_limit"] * 2


# --- runtime predictor ------------------------------------------------------ #

def test_predictor_returns_zero_without_history():
    assert g.predict_next_seconds([], 20) == 0.0


@pytest.mark.parametrize("history", [[(20, 1.0)], [(20, 1.0), (21, 2.1)], [(20, 1.0), (21, 0.9)]])
def test_predictor_never_predicts_faster_than_the_last_size(history):
    last_n, last_t = history[-1]
    assert g.predict_next_seconds(history, last_n + 1) >= last_t


def test_predictor_grows_with_the_gap():
    h = [(20, 1.0), (21, 2.0)]
    assert g.predict_next_seconds(h, 23) > g.predict_next_seconds(h, 22)
