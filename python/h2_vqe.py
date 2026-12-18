"""H2 VQE on my simulator: STO-3G, Jordan-Wigner, 4 qubits, UCCSD, minimised with scipy BFGS.

PySCF gives the integrals and the FCI reference, OpenFermion the qubit Hamiltonian.
Run:  python python/h2_vqe.py
"""

from __future__ import annotations

import functools
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qsim  # noqa: E402

BOND_ANGSTROM = 0.735
N_QUBITS = 4
N_ELECTRONS = 2
# Spin orbitals interleave (qubit 2i = orbital i up, 2i+1 = down), so HF is |0011>.
HF_OCCUPIED = (0, 1)

PauliSum = list[tuple[float, str]]  # [(coefficient, "XIZY"), ...]


@dataclass(frozen=True)
class H2Problem:
    bond_angstrom: float
    hamiltonian: PauliSum      # Pauli strings, rightmost character = qubit 0
    e_nuclear: float           # nuclear repulsion (already inside hamiltonian)
    e_hf: float                # PySCF restricted Hartree-Fock total energy
    e_fci: float               # PySCF FCI total energy


def to_our_pauli_string(term: tuple[tuple[int, str], ...], n_qubits: int) -> str:
    """OpenFermion term ((0, 'X'), (3, 'Z')) -> "ZIIX": same qubit numbers, rightmost = qubit 0."""
    chars = ["I"] * n_qubits
    for qubit, pauli in term:
        chars[n_qubits - 1 - qubit] = pauli
    return "".join(chars)


def qubit_operator_to_pauli_sum(op, n_qubits: int, imaginary: bool = False) -> PauliSum:
    """Real coefficients of a Hermitian operator; with imaginary=True, the a of each i*a."""
    out = []
    for term, coef in sorted(op.terms.items()):
        part, other = (coef.imag, coef.real) if imaginary else (coef.real, coef.imag)
        if abs(other) > 1e-12:
            raise ValueError(f"unexpected {'real' if imaginary else 'imaginary'} part in {term}: {coef}")
        if abs(part) > 1e-14:
            out.append((float(part), to_our_pauli_string(term, n_qubits)))
    return out


@functools.lru_cache(maxsize=None)
def build_h2(bond_angstrom: float = BOND_ANGSTROM) -> H2Problem:
    from openfermion import InteractionOperator, get_fermion_operator, jordan_wigner
    from openfermion.chem.molecular_data import spinorb_from_spatial
    from pyscf import ao2mo, fci, gto, scf

    mol = gto.M(atom=f"H 0 0 0; H 0 0 {bond_angstrom}", basis="sto-3g",
                unit="Angstrom", verbose=0)
    mf = scf.RHF(mol).run()
    e_fci = fci.FCI(mf).kernel()[0]

    c = mf.mo_coeff
    n_orb = c.shape[1]
    h1 = c.T @ mf.get_hcore() @ c
    eri = ao2mo.restore(1, ao2mo.kernel(mol, c), n_orb)  # chemists' (pq|rs)
    # OpenFermion's two-body array is [p,q,r,s] = (ps|qr), as in OpenFermion-PySCF.
    two_body = np.asarray(eri.transpose(0, 2, 3, 1), order="C")
    one_body_so, two_body_so = spinorb_from_spatial(h1, two_body)
    op = InteractionOperator(mol.energy_nuc(), one_body_so, 0.5 * two_body_so)
    qubit_h = jordan_wigner(get_fermion_operator(op))
    qubit_h.compress()

    return H2Problem(
        bond_angstrom=bond_angstrom,
        hamiltonian=qubit_operator_to_pauli_sum(qubit_h, N_QUBITS),
        e_nuclear=float(mol.energy_nuc()),
        e_hf=float(mf.e_tot),
        e_fci=float(e_fci),
    )


@functools.lru_cache(maxsize=None)
def uccsd_generators() -> tuple[PauliSum, ...]:
    """One Jordan-Wigner generator per UCCSD parameter (2 for H2/STO-3G).

    G_k = sum_j i a_j P_j, applied as prod_j exp(i theta_k a_j P_j)."""
    from openfermion import jordan_wigner, uccsd_singlet_generator, uccsd_singlet_paramsize

    n_params = uccsd_singlet_paramsize(N_QUBITS, N_ELECTRONS)
    gens = []
    for k in range(n_params):
        unit = np.zeros(n_params)
        unit[k] = 1.0
        g = jordan_wigner(uccsd_singlet_generator(unit, N_QUBITS, N_ELECTRONS))
        g.compress()
        gens.append(qubit_operator_to_pauli_sum(g, N_QUBITS, imaginary=True))
    return tuple(gens)


def append_pauli_exponential(c: qsim.Circuit, pauli: str, phi: float) -> None:
    """Append exp(i phi P) for a Pauli string P.

    Turn X (H) and Y (S^dag, H) into Z, CNOT-ladder the parity onto the last qubit,
    apply rz(-2 phi) (rz(t) = exp(-i t Z/2)), then undo.
    """
    n = len(pauli)
    qubits = [n - 1 - i for i, ch in enumerate(pauli) if ch != "I"]
    qubits.sort()
    if not qubits:
        return  # identity: only a global phase
    for q in qubits:
        p = pauli[n - 1 - q]
        if p == "X":
            c.h(q)
        elif p == "Y":
            c.phase(q, -math.pi / 2)
            c.h(q)
    for a, b in zip(qubits, qubits[1:]):
        c.cx(a, b)
    c.rz(qubits[-1], -2.0 * phi)
    for a, b in reversed(list(zip(qubits, qubits[1:]))):
        c.cx(a, b)
    for q in qubits:
        p = pauli[n - 1 - q]
        if p == "X":
            c.h(q)
        elif p == "Y":
            c.h(q)
            c.s(q)


def hartree_fock_circuit() -> qsim.Circuit:
    c = qsim.Circuit(N_QUBITS)
    for q in HF_OCCUPIED:
        c.x(q)
    return c


def uccsd_circuit(params) -> qsim.Circuit:
    """Hartree-Fock, then exp(theta_k G_k) for each parameter (one Trotter step)."""
    c = hartree_fock_circuit()
    for theta, generator in zip(params, uccsd_generators()):
        for a, pauli in generator:
            append_pauli_exponential(c, pauli, float(theta) * a)
    return c


def energy_of_state(state: qsim.State, hamiltonian: PauliSum) -> float:
    return sum(coef * state.expectation(p) for coef, p in hamiltonian)


def energy(params, hamiltonian: PauliSum) -> float:
    return energy_of_state(uccsd_circuit(params).simulate(), hamiltonian)


@dataclass(frozen=True)
class VQEResult:
    energy: float
    params: tuple[float, ...]
    n_evaluations: int
    converged: bool


def run_vqe(problem: H2Problem) -> VQEResult:
    n_params = len(uccsd_generators())
    # Start from zeros (= Hartree-Fock). Finite-difference gradients are good to ~1e-8,
    # so gtol=1e-6 is reachable; 1e-8 stops on "precision loss" at the same energy.
    res = minimize(energy, x0=np.zeros(n_params), args=(problem.hamiltonian,),
                   method="BFGS", options={"gtol": 1e-6})
    return VQEResult(float(res.fun), tuple(float(x) for x in res.x), int(res.nfev),
                     bool(res.success))


def main() -> None:
    problem = build_h2()
    e_hf_sim = energy_of_state(hartree_fock_circuit().simulate(), problem.hamiltonian)
    result = run_vqe(problem)
    print(f"H2 / STO-3G at {problem.bond_angstrom} A, Jordan-Wigner, {N_QUBITS} qubits, "
          f"{len(problem.hamiltonian)} Pauli terms, UCCSD with {len(result.params)} parameters")
    print(f"  nuclear repulsion     {problem.e_nuclear: .10f} Ha (included)")
    print(f"  HF   (PySCF)          {problem.e_hf: .10f} Ha")
    print(f"  HF   (our simulator)  {e_hf_sim: .10f} Ha")
    print(f"  VQE  (our simulator)  {result.energy: .10f} Ha   params {result.params}")
    print(f"  FCI  (PySCF)          {problem.e_fci: .10f} Ha")
    print(f"  VQE - FCI             {(result.energy - problem.e_fci) * 1e3: .6f} mHa "
          f"(chemical accuracy: 1.6 mHa)")


if __name__ == "__main__":
    main()
