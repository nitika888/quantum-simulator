"""Measurement: single-qubit collapse and multi-shot sampling."""

import numpy as np
import pytest

import qsim
import qsim_ref as ref
from test_random_circuits import run_random_circuit


def test_measure_basis_states_is_deterministic():
    s = qsim.State(2)
    s.x(1)
    assert s.measure(0) == 0
    assert s.measure(1) == 1
    np.testing.assert_allclose(s.amplitudes(), [0, 0, 1, 0], atol=1e-12)


@pytest.mark.parametrize("n", [1, 3, 5])
@pytest.mark.parametrize("seed", range(5))
def test_prob_one_matches_oracle(n, seed):
    sim, psi = run_random_circuit(n, n_gates=30, seed=seed)
    for q in range(n):
        assert sim.prob_one(q) == pytest.approx(ref.prob_one(psi, n, q), abs=1e-10)


@pytest.mark.parametrize("n", [2, 4])
@pytest.mark.parametrize("seed", range(5))
def test_collapse_matches_oracle(n, seed):
    sim, psi = run_random_circuit(n, n_gates=30, seed=seed)
    sim.seed(seed)
    q = seed % n
    outcome = sim.measure(q)
    np.testing.assert_allclose(
        sim.amplitudes(), ref.collapse(psi, n, q, outcome), atol=1e-10
    )
    assert sim.prob_one(q) == pytest.approx(outcome, abs=1e-12)


def test_bell_pair_outcomes_agree():
    for seed in range(50):
        s = qsim.State(2, seed=seed)
        s.h(0)
        s.cx(0, 1)
        assert s.measure(0) == s.measure(1)


def test_measure_frequencies_follow_born_rule():
    theta = 1.2  # P(1) = sin^2(theta / 2)
    trials = 20000
    ones = 0
    for seed in range(trials):
        s = qsim.State(1, seed=seed)
        s.ry(0, theta)
        ones += s.measure(0)
    p = np.sin(theta / 2) ** 2
    sigma = np.sqrt(p * (1 - p) / trials)
    assert abs(ones / trials - p) < 5 * sigma


def test_sample_matches_probabilities():
    sim, _ = run_random_circuit(3, n_gates=30, seed=7)
    sim.seed(42)
    shots = 200_000
    before = sim.amplitudes()
    counts = np.bincount(sim.sample(shots), minlength=8)
    np.testing.assert_array_equal(sim.amplitudes(), before)  # state untouched
    p = sim.probabilities()
    sigma = np.sqrt(p * (1 - p) / shots)
    assert np.all(np.abs(counts / shots - p) < 5 * sigma + 1e-12)


def test_sample_never_returns_zero_probability_states():
    s = qsim.State(3, seed=1)
    s.h(0)
    s.cx(0, 2)  # only indices 0b000 and 0b101 possible
    assert set(np.unique(s.sample(5000)).tolist()) <= {0, 5}


def test_same_seed_same_results():
    a = qsim.State(4, seed=123)
    b = qsim.State(4, seed=123)
    for s in (a, b):
        for q in range(4):
            s.h(q)
    np.testing.assert_array_equal(a.sample(100), b.sample(100))
    assert [a.measure(q) for q in range(4)] == [b.measure(q) for q in range(4)]


def test_sample_edge_cases():
    s = qsim.State(2)
    assert s.sample(0).shape == (0,)
    with pytest.raises(ValueError):
        s.sample(-1)
    with pytest.raises(ValueError):
        s.measure(2)
