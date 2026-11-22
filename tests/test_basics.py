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


def test_swap_moves_a_basis_state():
    s = qsim.State(3)
    s.x(0)  # |001> -> index 1
    s.swap(0, 2)  # -> |100> -> index 4
    assert s.amplitudes()[4] == pytest.approx(1)


def test_swap_leaves_equal_bits_alone_and_is_symmetric():
    a = qsim.State(2)
    a.h(0)
    a.t(1)
    b = qsim.State(2)
    b.h(0)
    b.t(1)
    a.swap(0, 1)
    b.swap(1, 0)
    np.testing.assert_allclose(a.amplitudes(), b.amplitudes(), atol=1e-12)
    c = qsim.State(2)  # |00> is unchanged by swap
    c.swap(0, 1)
    assert c.amplitudes()[0] == pytest.approx(1)


def test_swap_equals_three_cnots():
    a = qsim.State(2)
    a.h(0)
    a.t(0)
    a.x(1)
    b = qsim.State(2)
    b.h(0)
    b.t(0)
    b.x(1)
    a.swap(0, 1)
    b.cx(0, 1)
    b.cx(1, 0)
    b.cx(0, 1)
    np.testing.assert_allclose(a.amplitudes(), b.amplitudes(), atol=1e-12)


def test_phase_special_cases():
    for angle, gate in [(np.pi, "z"), (np.pi / 2, "s"), (np.pi / 4, "t")]:
        a = qsim.State(1)
        a.h(0)
        a.phase(0, angle)
        b = qsim.State(1)
        b.h(0)
        getattr(b, gate)(0)
        np.testing.assert_allclose(a.amplitudes(), b.amplitudes(), atol=1e-12)


def test_rotations_by_pi_are_paulis_up_to_global_phase():
    # Rx(pi) = -i X, Ry(pi) = -i Y, Rz(pi) = -i Z
    for rot, gate in [("rx", "x"), ("ry", "y"), ("rz", "z")]:
        a = qsim.State(1)
        a.h(0)
        a.s(0)  # generic state so the Pauli action is visible
        getattr(a, rot)(0, np.pi)
        b = qsim.State(1)
        b.h(0)
        b.s(0)
        getattr(b, gate)(0)
        np.testing.assert_allclose(a.amplitudes(), -1j * b.amplitudes(), atol=1e-12)


def test_rotation_by_zero_is_identity():
    s = qsim.State(2)
    s.h(0)
    before = s.amplitudes()
    for name in ("rx", "ry", "rz", "phase"):
        getattr(s, name)(1, 0.0)
    np.testing.assert_allclose(s.amplitudes(), before, atol=1e-12)


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        qsim.State(0)
    s = qsim.State(2)
    with pytest.raises(ValueError):
        s.h(2)
    with pytest.raises(ValueError):
        s.cx(1, 1)
    with pytest.raises(ValueError):
        s.swap(0, 0)
    with pytest.raises(ValueError):
        s.rx(2, 0.5)
    with pytest.raises(ValueError):
        s.apply_1q(0, np.eye(3))
