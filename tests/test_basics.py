"""Hand-checkable states: Bell, GHZ, endianness, input validation."""

import numpy as np
import pytest

import qsim

R = 1 / np.sqrt(2)


def test_initial_state_is_all_zeros():
    s = qsim.State(3)
    amps = s.amplitudes()
    assert amps.shape == (8,)
    assert amps[0] == 1
    assert np.count_nonzero(amps) == 1


def test_x_endianness_qubit_0_is_least_significant_bit():
    s = qsim.State(3)
    s.x(2)  # |q2 q1 q0> = |100> -> index 4
    assert s.amplitudes()[4] == pytest.approx(1)

    s = qsim.State(3)
    s.x(0)  # |001> -> index 1
    assert s.amplitudes()[1] == pytest.approx(1)


def test_hadamard_makes_uniform_superposition():
    s = qsim.State(1)
    s.h(0)
    np.testing.assert_allclose(s.amplitudes(), [R, R], atol=1e-12)


def test_bell_state():
    s = qsim.State(2)
    s.h(0)
    s.cx(0, 1)
    np.testing.assert_allclose(s.amplitudes(), [R, 0, 0, R], atol=1e-12)


def test_ghz_5_qubits():
    n = 5
    s = qsim.State(n)
    s.h(0)
    for i in range(n - 1):
        s.cx(i, i + 1)
    expected = np.zeros(2**n, dtype=complex)
    expected[0] = R
    expected[-1] = R
    np.testing.assert_allclose(s.amplitudes(), expected, atol=1e-12)
    p = s.probabilities()
    assert p[0] == pytest.approx(0.5)
    assert p[-1] == pytest.approx(0.5)
    assert p.sum() == pytest.approx(1.0)


def test_hzh_equals_x():
    a = qsim.State(1)
    a.h(0)
    a.z(0)
    a.h(0)
    b = qsim.State(1)
    b.x(0)
    np.testing.assert_allclose(a.amplitudes(), b.amplitudes(), atol=1e-12)


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        qsim.State(0)
    s = qsim.State(2)
    with pytest.raises(ValueError):
        s.h(2)
    with pytest.raises(ValueError):
        s.cx(1, 1)
    with pytest.raises(ValueError):
        s.apply_1q(0, np.eye(3))
