"""H2 VQE on both simulators: Hamiltonian, ordering, and chemical accuracy at 0.735 Å."""

import numpy as np
import pytest

import h2_vqe as h

CHEM = h.CHEMICAL_ACCURACY_HA


@pytest.fixture(scope="module")
def eq():
    return h.problem(h.EQUILIBRIUM_ANGSTROM)


@pytest.fixture(scope="module")
def cudaq_backend():
    pytest.importorskip("cudaq")
    import cudaq_backend
    return cudaq_backend


def test_hamiltonian_has_15_pauli_terms_including_identity(eq):
    assert len(eq.hamiltonian) == 15
    assert sum(1 for _, p in eq.hamiltonian if set(p) == {"I"}) == 1


def test_cudaq_receives_the_same_15_terms(eq, cudaq_backend):
    assert h.cudaq_term_count(eq.hamiltonian) == 15


def test_hamiltonian_matches_openfermionpyscf_spectrum(eq):
    """Independent route to the same Hamiltonian (OpenFermion-PySCF)."""
    from openfermion import get_sparse_operator
    op, mol = h.openfermionpyscf_hamiltonian(h.EQUILIBRIUM_ANGSTROM)
    theirs = np.linalg.eigvalsh(get_sparse_operator(op, n_qubits=4).toarray())
    assert len(op.terms) == 15
    assert theirs[0] == pytest.approx(eq.e_fci, abs=1e-9)
    assert mol.fci_energy == pytest.approx(eq.e_fci, abs=1e-9)


def test_cudaq_hartree_fock_energy_matches_pyscf(eq, cudaq_backend):
    """Zero parameters = Hartree-Fock |0011>. A qubit-order or term-mapping error
    in the CUDA-Q SpinOperator would move this energy."""
    e = h.cudaq_energy_fn(eq.hamiltonian)(np.zeros(h.cudaq_num_parameters()))
    assert e == pytest.approx(eq.e_hf, abs=1e-10)


def test_cudaq_spin_operator_ground_state_matches_fci(eq, cudaq_backend):
    op = cudaq_backend.spin_operator(eq.hamiltonian)
    ev = np.linalg.eigvalsh(np.array(op.to_matrix()))
    assert ev[0] == pytest.approx(eq.e_fci, abs=1e-9)


def test_parameter_counts():
    assert h.own_num_parameters() == 2  # singlet UCCSD: 1 single + 1 double


def test_cudaq_parameter_count(cudaq_backend):
    assert h.cudaq_num_parameters() == 3  # alpha single, beta single, double


def test_shared_optimizer_reproduces_phase1_vqe(eq):
    """`minimize_bfgs` on the own simulator is the phase 1 VQE, not a re-implementation."""
    from own_sim import load_phase1_vqe
    phase1 = load_phase1_vqe().run_vqe(load_phase1_vqe().build_h2(h.EQUILIBRIUM_ANGSTROM))
    shared = h.minimize_bfgs(h.own_energy_fn(eq.hamiltonian), np.zeros(2))
    assert shared.energy == pytest.approx(phase1.energy, abs=1e-12)
    assert shared.n_evaluations == phase1.n_evaluations


def test_own_vqe_within_chemical_accuracy_at_equilibrium(eq):
    run = h.minimize_bfgs(h.own_energy_fn(eq.hamiltonian), np.zeros(h.own_num_parameters()))
    assert run.converged
    assert abs(run.energy - eq.e_fci) < CHEM
    assert run.energy < eq.e_hf - 10 * CHEM  # recovered the correlation energy
    assert run.history[0] == pytest.approx(eq.e_hf, abs=1e-10)


def test_cudaq_vqe_within_chemical_accuracy_at_equilibrium(eq, cudaq_backend):
    run = h.minimize_bfgs(h.cudaq_energy_fn(eq.hamiltonian), np.zeros(h.cudaq_num_parameters()))
    assert run.converged
    assert abs(run.energy - eq.e_fci) < CHEM
    assert run.energy < eq.e_hf - 10 * CHEM


def test_warm_started_sweep_stays_within_chemical_accuracy():
    rows = h.sweep([0.5, 1.5, 2.5], use_cudaq=False, log=lambda _m: None)
    assert all(abs(r.err_own_mha) < 1.6 for r in rows)


def test_hydrogen_atom_uhf_energy():
    assert h.hydrogen_atom_uhf() == pytest.approx(-0.4666, abs=1e-3)


def test_bond_length_grid():
    grid = h.bond_lengths()
    assert len(grid) == 45 and grid[0] == 0.30 and grid[-1] == 2.50
    assert grid[9] == 0.75
