"""H2 VQE (STO-3G, Jordan-Wigner, 4 qubits, UCCSD) on our own simulator.

Checked in order, so a failure points at the right stage:
  1. Ordering: Hartree-Fock on our simulator reproduces PySCF's HF energy.
  2. Hamiltonian: exact diagonalisation of our Pauli strings (full matrices
     from the NumPy Kronecker oracle, independent of the simulator) gives
     PySCF's FCI energy, and agrees with OpenFermion's own sparse matrix.
  3. Gates: every Pauli-exponential circuit equals scipy's expm(i phi P), and
     the whole UCCSD circuit equals expm of the generators applied to HF.
  4. VQE: within chemical accuracy (1.6 mHa) of exact diagonalisation and FCI.
"""

import itertools

import numpy as np
import pytest
from scipy.linalg import expm

import h2_vqe as v
import qsim
import qsim_ref as ref

CHEMICAL_ACCURACY = 1.6e-3  # Hartree


def pauli_matrix(pauli: str) -> np.ndarray:
    """Full matrix of a Pauli string, rightmost character = qubit 0."""
    return ref._kron_all([ref.PAULI[ch] for ch in reversed(pauli)])


def pauli_sum_matrix(terms) -> np.ndarray:
    return sum(c * pauli_matrix(p) for c, p in terms)


@pytest.fixture(scope="module")
def problem():
    return v.build_h2()


@pytest.fixture(scope="module")
def vqe(problem):
    return v.run_vqe(problem)


def test_hartree_fock_on_our_simulator_matches_pyscf(problem):
    hf = v.energy_of_state(v.hartree_fock_circuit().simulate(), problem.hamiltonian)
    assert hf == pytest.approx(problem.e_hf, abs=1e-10)


def test_hamiltonian_is_hermitian_and_includes_nuclear_repulsion(problem):
    h = pauli_sum_matrix(problem.hamiltonian)
    np.testing.assert_allclose(h, h.conj().T, atol=1e-14)
    # With no electrons (|0000>) the only energy left is nuclear repulsion.
    assert v.energy_of_state(qsim.State(4), problem.hamiltonian) == pytest.approx(
        problem.e_nuclear, abs=1e-12)


def test_exact_diagonalisation_matches_pyscf_fci(problem):
    e_exact = np.linalg.eigvalsh(pauli_sum_matrix(problem.hamiltonian))[0]
    assert e_exact == pytest.approx(problem.e_fci, abs=1e-9)


def test_our_pauli_strings_match_openfermion_spectrum(problem):
    # OpenFermion's sparse matrix uses the opposite qubit order, so compare
    # spectra (unchanged by reordering qubits), not matrices.
    from openfermion import get_sparse_operator, QubitOperator
    op = QubitOperator()
    for coef, pauli in problem.hamiltonian:
        term = tuple((3 - i, ch) for i, ch in enumerate(pauli) if ch != "I")
        op += QubitOperator(term, coef)
    ours = np.linalg.eigvalsh(pauli_sum_matrix(problem.hamiltonian))
    theirs = np.linalg.eigvalsh(get_sparse_operator(op, n_qubits=4).toarray())
    np.testing.assert_allclose(ours, theirs, atol=1e-12)


def random_prefix(seed):
    """A circuit that prepares a random entangled 4-qubit state."""
    rng = np.random.default_rng(seed)
    c = qsim.Circuit(4)
    for q in range(4):
        c.ry(q, float(rng.uniform(0, np.pi))).rz(q, float(rng.uniform(0, 2 * np.pi)))
    c.cx(0, 1).cx(1, 2).cx(2, 3)
    for q in range(4):
        c.rx(q, float(rng.uniform(0, np.pi)))
    return c


def test_every_pauli_exponential_matches_expm():
    # All 255 non-identity 4-qubit Pauli strings, each on a random state.
    for k, chars in enumerate(itertools.product("IXYZ", repeat=4)):
        pauli = "".join(chars)
        if pauli == "IIII":
            continue
        phi = 0.37 + 0.01 * k
        prefix = random_prefix(seed=k)
        before = prefix.simulate().amplitudes()
        v.append_pauli_exponential(prefix, pauli, phi)
        expected = expm(1j * phi * pauli_matrix(pauli)) @ before
        np.testing.assert_allclose(prefix.simulate().amplitudes(), expected, atol=1e-12,
                                   err_msg=pauli)


@pytest.mark.parametrize("params", [(0.3, -0.7), (-1.1, 0.2), (0.0, -0.0559)])
def test_uccsd_circuit_equals_expm_of_generators(params):
    # Our circuit applies the Pauli terms of each generator one by one. That
    # equals expm of the whole generator only if those terms commute, which
    # this checks along with the gate sequence.
    psi = np.zeros(16, dtype=complex)
    psi[0b0011] = 1.0  # Hartree-Fock
    for theta, gen in zip(params, v.uccsd_generators()):
        g = sum(1j * a * pauli_matrix(p) for a, p in gen)
        psi = expm(theta * g) @ psi
    np.testing.assert_allclose(v.uccsd_circuit(params).simulate().amplitudes(), psi,
                               atol=1e-12)


def test_vqe_reaches_chemical_accuracy(problem, vqe):
    e_exact = np.linalg.eigvalsh(pauli_sum_matrix(problem.hamiltonian))[0]
    print(f"\nHF {problem.e_hf:.10f}  VQE {vqe.energy:.10f}  "
          f"exact {e_exact:.10f}  FCI {problem.e_fci:.10f}  params {vqe.params}")
    assert vqe.converged
    assert abs(vqe.energy - e_exact) < CHEMICAL_ACCURACY
    assert abs(vqe.energy - problem.e_fci) < CHEMICAL_ACCURACY
    # VQE is variational, so it can't go below the exact ground state...
    assert vqe.energy >= e_exact - 1e-10
    # ...and it must recover the correlation energy HF misses (~20 mHa here).
    assert vqe.energy < problem.e_hf - 10 * CHEMICAL_ACCURACY
