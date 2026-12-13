"""Pauli-string expectation values <psi|P|psi>."""

import itertools

import numpy as np
import pytest

import qsim
import qsim_ref as ref
from test_random_circuits import run_random_circuit


def test_z_on_basis_states():
    s = qsim.State(1)
    assert s.expectation("Z") == pytest.approx(1)
    s.x(0)
    assert s.expectation("Z") == pytest.approx(-1)


def test_rightmost_character_is_qubit_0():
    s = qsim.State(3)
    s.x(0)  # |001>
    assert s.expectation("IIZ") == pytest.approx(-1)  # qubit 0
    assert s.expectation("ZII") == pytest.approx(1)  # qubit 2


def test_x_and_y_on_their_eigenstates():
    plus = qsim.State(1)
    plus.h(0)  # |+>, X eigenvalue +1
    assert plus.expectation("X") == pytest.approx(1)
    assert plus.expectation("Z") == pytest.approx(0, abs=1e-12)
    plus_i = qsim.State(1)
    plus_i.h(0)
    plus_i.s(0)  # |+i>, Y eigenvalue +1
    assert plus_i.expectation("Y") == pytest.approx(1)


def test_bell_pair_correlations():
    s = qsim.State(2)
    s.h(0)
    s.cx(0, 1)  # (|00> + |11>)/sqrt2
    assert s.expectation("ZZ") == pytest.approx(1)
    assert s.expectation("XX") == pytest.approx(1)
    assert s.expectation("YY") == pytest.approx(-1)
    assert s.expectation("IZ") == pytest.approx(0, abs=1e-12)


def test_z_matches_prob_one():
    # <Z_q> = P(0) - P(1) = 1 - 2 P(1)
    sim, _ = run_random_circuit(4, n_gates=30, seed=3)
    for q in range(4):
        label = "I" * (3 - q) + "Z" + "I" * q
        assert sim.expectation(label) == pytest.approx(1 - 2 * sim.prob_one(q), abs=1e-10)


@pytest.mark.parametrize("n", [1, 2, 3])
@pytest.mark.parametrize("seed", range(4))
def test_every_pauli_string_matches_oracle(n, seed):
    sim, psi = run_random_circuit(n, n_gates=30, seed=seed)
    for chars in itertools.product("IXYZ", repeat=n):
        p = "".join(chars)
        v = sim.expectation(p)
        assert v == pytest.approx(ref.expectation(psi, p), abs=1e-10)
        assert -1 - 1e-12 <= v <= 1 + 1e-12


def test_invalid_pauli_strings_raise():
    s = qsim.State(2)
    with pytest.raises(ValueError):
        s.expectation("Z")  # wrong length
    with pytest.raises(ValueError):
        s.expectation("ZA")  # bad character
