"""Run the same circuits on my C++ simulator (qsim) and on Qiskit Aer, and
compare the final probability vectors exactly (no sampling).

Needs the qsim module built in <repo>/python/ (run `make test` in the repo root).
Run:  python compare_simulators.py      (after maxcut_qaoa.py, for the angles)
Writes results/comparison.csv.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
REPO_PYTHON = HERE.parents[1] / "python"  # <repo>/python holds the built qsim module
sys.path.insert(0, str(REPO_PYTHON))
# Import qsim before qiskit_aer. Both use OpenMP: on macOS qsim links Homebrew's libomp,
# Aer ships its own copy. Loaded first, qsim's copy is the only one and Aer
# reuses it; the other way round both load and qsim crashes from 17 qubits.
import qsim  # noqa: E402

from qiskit import QuantumCircuit
from qiskit.circuit.library import QAOAAnsatz
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_addon_opt_mapper.applications import Maxcut
from qiskit_addon_opt_mapper.converters import OptimizationProblemToQubo
from qiskit_addon_opt_mapper.translators import to_ising
from qiskit_aer import AerSimulator
import rustworkx as rx

THRESHOLD = 1e-6
BASIS = ["h", "rx", "ry", "rz", "cx"]  # gates the translator below handles


# --- circuits (Qiskit, no measurements) ---

def bell():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    return qc


def ghz(n):
    qc = QuantumCircuit(n)
    qc.h(0)
    for i in range(n - 1):
        qc.cx(i, i + 1)
    return qc


def asymmetric():
    """Different angle on each qubit: reversing the qubit order changes the result."""
    qc = QuantumCircuit(4)
    qc.x(0)
    qc.ry(0.4, 1)
    qc.rx(1.1, 3)
    qc.cx(0, 2)
    qc.h(2)
    qc.rz(0.9, 2)
    qc.cx(2, 1)
    return qc


def qaoa_circuit(saved):
    """The max-cut QAOA ansatz with the optimised angles from maxcut_qaoa.py."""
    graph = rx.PyGraph()
    graph.add_nodes_from(range(5))
    graph.add_edges_from([tuple(e) for e in saved["edges"]])
    qubo = OptimizationProblemToQubo().convert(Maxcut(graph).to_optimization_problem())
    cost_hamiltonian, _ = to_ising(qubo)
    ansatz = QAOAAnsatz(cost_operator=cost_hamiltonian, reps=2)  # no measure_all
    assert [p.name for p in ansatz.parameters] == saved["parameter_names"]
    return ansatz.assign_parameters(saved["optimal_parameters"])


def to_basis(qc):
    """Decompose into BASIS gates. No coupling map, so qubits are not moved."""
    pm = generate_preset_pass_manager(optimization_level=0, basis_gates=BASIS)
    return pm.run(qc)


# --- run on each simulator ---

def to_qsim(qc):
    """Translate a Qiskit circuit (BASIS gates only) into a qsim.Circuit."""
    c = qsim.Circuit(qc.num_qubits)
    for inst in qc.data:
        name = inst.operation.name
        qubits = [qc.find_bit(q).index for q in inst.qubits]
        if name in ("h", "x"):
            getattr(c, name)(qubits[0])
        elif name in ("rx", "ry", "rz"):
            getattr(c, name)(qubits[0], float(inst.operation.params[0]))
        elif name == "cx":
            c.cx(qubits[0], qubits[1])
        elif name != "barrier":
            raise ValueError(f"no qsim translation for gate {name!r}")
    return c


def qsim_probs(qc):
    return to_qsim(qc).simulate().probabilities()


def aer_probs(qc):
    qc = qc.copy()
    qc.save_statevector()
    state = AerSimulator(method="statevector").run(qc).result().get_statevector()
    return np.abs(np.asarray(state)) ** 2


# --- max-cut helpers ---

def cut_value(index, edges):
    """Cut size of basis state `index`; node k is bit k (qubit 0 = least significant)."""
    return sum(w for u, v, w in edges if (index >> u) & 1 != (index >> v) & 1)


def p_optimal_cut(probs, edges):
    cuts = np.array([cut_value(i, edges) for i in range(len(probs))])
    return float(probs[cuts == cuts.max()].sum()), int((cuts == cuts.max()).sum())


def main():
    saved = json.loads((RESULTS / "qaoa_result.json").read_text(encoding="utf-8"))
    circuits = {"bell": bell(), "asymmetric": asymmetric()}
    for n in (3, 5, 8, 18):  # 18: qsim runs its gates on OpenMP threads from 17
        circuits[f"ghz_{n}"] = ghz(n)
    circuits["qaoa_maxcut"] = qaoa_circuit(saved)

    rows, probs = [], {}
    for name, qc in circuits.items():
        qc = to_basis(qc)  # both simulators run the same decomposed circuit
        p_qsim, p_aer = qsim_probs(qc), aer_probs(qc)
        probs[name] = (p_qsim, p_aer)
        diff = float(np.max(np.abs(p_qsim - p_aer)))
        rows.append({"circuit": name, "n_qubits": qc.num_qubits,
                     "max_abs_diff": f"{diff:.3e}", "passed": diff < THRESHOLD})

    with open(RESULTS / "comparison.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"{'circuit':<12} {'qubits':>6} {'max |p_qsim - p_aer|':>21}  passed")
    for r in rows:
        print(f"{r['circuit']:<12} {r['n_qubits']:>6} {r['max_abs_diff']:>21}  {r['passed']}")

    edges = saved["edges"]
    p_qsim, p_aer = probs["qaoa_maxcut"]
    (pq, n_opt), (pa, _) = p_optimal_cut(p_qsim, edges), p_optimal_cut(p_aer, edges)
    print(f"\nQAOA, probability of an optimal cut ({n_opt} of {len(p_qsim)} splits are optimal):")
    print(f"  exact, qsim: {pq:.6f}")
    print(f"  exact, Aer:  {pa:.6f}")
    print(f"  sampled in maxcut_qaoa.py ({saved['shots']} shots, has sampling noise): "
          f"{saved['p_optimal_cut_sampled']}")
    print("Wrote", RESULTS / "comparison.csv")
    return all(r["passed"] for r in rows)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
