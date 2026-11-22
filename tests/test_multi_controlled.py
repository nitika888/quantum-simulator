"""Multi-controlled gates: Toffoli truth table, MCZ phase, reduction to cx."""

import itertools

import numpy as np
import pytest

import qsim
import qsim_ref as ref


def basis_state(n, index):
    s = qsim.State(n)
    for q in range(n):
        if index >> q & 1:
            s.x(q)
    return s


def test_toffoli_truth_table():
    # ccx(0, 1, 2) flips qubit 2 only when qubits 0 and 1 are both 1.
    for index in range(8):
        s = basis_state(3, index)
        s.ccx(0, 1, 2)
        expected = index ^ 0b100 if (index & 0b011) == 0b011 else index
        assert s.amplitudes()[expected] == pytest.approx(1)


def test_mcz_flips_only_the_all_ones_amplitude():
    n = 4
    s = qsim.State(n)
    for q in range(n):
        s.h(q)
    s.mcz([0, 1, 2], 3)
    expected = np.full(2**n, 0.25, dtype=complex)
    expected[-1] = -0.25
    np.testing.assert_allclose(s.amplitudes(), expected, atol=1e-12)


def test_mcz_is_symmetric_in_its_qubits():
    # MCZ only puts a minus sign on |11..1>, so which qubit is "target" is irrelevant.
    def prepared():
        s = qsim.State(3)
        for q, th in enumerate([0.3, 1.1, 2.0]):
            s.ry(q, th)
        return s

    results = []
    for perm in itertools.permutations(range(3)):
        s = prepared()
        s.mcz(list(perm[:2]), perm[2])
        results.append(s.amplitudes())
    for r in results[1:]:
        np.testing.assert_allclose(r, results[0], atol=1e-12)


def test_one_control_matches_cx_and_zero_controls_matches_x():
    a, b = qsim.State(2), qsim.State(2)
    for s in (a, b):
        s.h(0)
    a.mcx([0], 1)
    b.cx(0, 1)
    np.testing.assert_allclose(a.amplitudes(), b.amplitudes(), atol=1e-12)

    c, d = qsim.State(2), qsim.State(2)
    c.mcx([], 1)
    d.x(1)
    np.testing.assert_allclose(c.amplitudes(), d.amplitudes(), atol=1e-12)


@pytest.mark.parametrize("n", [3, 5])
def test_mcx_matches_oracle_with_all_but_one_control(n):
    rng = np.random.default_rng(n)
    s = qsim.State(n)
    psi = ref.zero_state(n)
    for q in range(n):
        th = float(rng.uniform(0, np.pi))
        s.ry(q, th)
        psi = ref.apply_1q(psi, n, q, ref.ry(th))
    controls, target = list(range(1, n)), 0
    s.mcx(controls, target)
    psi = ref.apply_multi_controlled_1q(psi, n, controls, target, ref.X)
    np.testing.assert_allclose(s.amplitudes(), psi, atol=1e-10)


def test_invalid_multi_controlled_inputs_raise():
    s = qsim.State(3)
    with pytest.raises(ValueError):
        s.ccx(0, 0, 2)  # repeated control
    with pytest.raises(ValueError):
        s.ccx(0, 1, 1)  # control equals target
    with pytest.raises(ValueError):
        s.mcz([0, 3], 1)  # control out of range
    with pytest.raises(ValueError):
        s.apply_multi_controlled_1q([0], 1, np.eye(3))
