"""Max-cut on a 5-node graph with QAOA, on the local Aer simulator.

Follows IBM's "Quantum approximate optimization algorithm" tutorial, with two
differences: it runs on the Aer simulator instead of real IBM hardware, and it
uses no error mitigation (Aer is noise-free).

Run:  python maxcut_qaoa.py [--seed 42]
Writes plots and results/qaoa_result.json next to this file.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save plots to files instead of opening windows
import matplotlib.pyplot as plt
import numpy as np
import rustworkx as rx
from qiskit.circuit.library import QAOAAnsatz
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_addon_opt_mapper.applications import Maxcut
from qiskit_addon_opt_mapper.converters import OptimizationProblemToQubo
from qiskit_addon_opt_mapper.translators import to_ising
from qiskit_aer import AerSimulator
from qiskit_aer.primitives import EstimatorV2 as AerEstimator
from qiskit_aer.primitives import SamplerV2 as AerSampler
from rustworkx.visualization import mpl_draw as draw_graph
from scipy.optimize import minimize

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=42, help="seed for transpiler and Aer")
args = parser.parse_args()
SEED = args.seed

RESULTS = Path(__file__).resolve().parent / "results"
RESULTS.mkdir(exist_ok=True)

# n=5 nodes
n = 5
edge_list = [
    (0, 1, 1.0),
    (0, 2, 1.0),
    (0, 4, 1.0),
    (1, 2, 1.0),
    (2, 3, 1.0),
    (3, 4, 1.0),
]
graph = rx.PyGraph()
graph.add_nodes_from(np.arange(0, n, 1))
graph.add_edges_from(edge_list)
plt.figure()
draw_graph(graph, node_size=600, node_color="hotpink", with_labels=True)
plt.savefig(RESULTS / "qaoa_graph.png", dpi=150)

# 1: map classical inputs to a quantum problem
maxcut = Maxcut(graph)
maxcut_problem = maxcut.to_optimization_problem()
print(maxcut_problem.prettyprint())

# build the cost hamiltonian
qubo = OptimizationProblemToQubo().convert(maxcut_problem)
cost_hamiltonian, offset = to_ising(qubo)  # max -> min form
print("Cost Function Hamiltonian:", cost_hamiltonian)
print("Offset:", offset)

# build the qaoa ansatz circuit
circuit = QAOAAnsatz(cost_operator=cost_hamiltonian, reps=2)
circuit.measure_all()
circuit.draw("mpl", filename=RESULTS / "qaoa_circuit.png")

# 2: optimize the circuit (tutorial: for an IBM backend; here: for Aer)
backend = AerSimulator()
pm = generate_preset_pass_manager(optimization_level=3, backend=backend, seed_transpiler=SEED)
candidate_circuit = pm.run(circuit)

# 3: execute. Tutorial: IBM Runtime Estimator in a Session, with error mitigation.
# Here: Aer Estimator, no mitigation. The circuit still has its measurements, so
# Aer runs 1024 shots and the cost is a sampled estimate; the seed fixes that noise.
initial_gamma = np.pi
initial_beta = np.pi / 2
init_params = [initial_beta, initial_beta, initial_gamma, initial_gamma]


def cost_func_estimator(params, ansatz, hamiltonian, estimator):
    isa_hamiltonian = hamiltonian.apply_layout(ansatz.layout)
    pub = (ansatz, isa_hamiltonian, params)
    job = estimator.run([pub])
    results = job.result()[0]
    cost = results.data.evs
    objective_func_vals.append(cost)
    return cost


objective_func_vals = []
estimator = AerEstimator(options={"run_options": {"seed_simulator": SEED}})

result = minimize(
    cost_func_estimator,
    init_params,
    args=(candidate_circuit, cost_hamiltonian, estimator),
    method="COBYLA",
    tol=1e-2,
)
print(result)

# convergence plot
plt.figure(figsize=(12, 6))
plt.plot(objective_func_vals)
plt.xlabel("Iteration")
plt.ylabel("Cost")
plt.title("QAOA max-cut: cost per optimiser iteration (Aer, 5 nodes)")
plt.savefig(RESULTS / "qaoa_convergence.png", dpi=150)

# sample the optimised circuit (tutorial: IBM Runtime Sampler; here: Aer Sampler)
optimized_circuit = candidate_circuit.assign_parameters(result.x)
sampler = AerSampler(seed=SEED)
shots = 10_000
job = sampler.run([(optimized_circuit,)], shots=shots)
counts_int = job.result()[0].data.meas.get_int_counts()
counts_bin = job.result()[0].data.meas.get_counts()
final_distribution_int = {key: val / shots for key, val in counts_int.items()}
final_distribution_bin = {key: val / shots for key, val in counts_bin.items()}
print(final_distribution_int)


# post-process: turn the most likely bitstring into 2 groups of nodes
def to_bitstring(integer, num_bits):
    result = np.binary_repr(integer, width=num_bits)
    return [int(digit) for digit in result]


keys = list(final_distribution_int.keys())
values = list(final_distribution_int.values())
most_likely = keys[np.argmax(np.abs(values))]
most_likely_bitstring = to_bitstring(most_likely, len(graph))
# Qiskit bitstrings are reversed: the last character is node (qubit) 0.
# Reverse so that most_likely_bitstring[i] is node i.
most_likely_bitstring.reverse()

print("Result bitstring:", most_likely_bitstring)

partition = maxcut.interpret(np.array(most_likely_bitstring))
print("Partition:", partition)

# distribution plot, the top 4 bars in hotpink
plt.rcParams.update({"font.size": 10})
labels = sorted(final_distribution_bin)
probs = np.array([final_distribution_bin[b] for b in labels])
top_4 = np.argsort(probs)[-4:]
colors = ["hotpink" if i in top_4 else "lightpink" for i in range(len(labels))]
plt.figure(figsize=(11, 6))
plt.bar(labels, probs, color=colors)
plt.xticks(rotation=45)
plt.title("Result Distribution")
plt.xlabel("Bitstrings (reversed)")
plt.ylabel("Probability")
plt.tight_layout()
plt.savefig(RESULTS / "qaoa_distribution.png", dpi=150)


# brute force check
def cut_value(bits):
    return sum(w for u, v, w in edge_list if bits[u] != bits[v])


# format(i) puts node 0 last, so reverse it (same as Qiskit's bitstrings)
best = max(cut_value(format(i, f"0{n}b")[::-1]) for i in range(2**n))
qaoa_cut = cut_value(most_likely_bitstring)
p_opt = sum(p for b, p in final_distribution_bin.items() if cut_value(b[::-1]) == best)
print("QAOA cut:", qaoa_cut)
print("True best cut:", best)
print("Probability of an optimal cut:", round(p_opt, 6))

summary = {
    "seed": SEED,
    "shots": shots,
    "edges": edge_list,
    "offset": offset,
    "parameter_names": [p.name for p in candidate_circuit.parameters],
    "optimal_parameters": [float(x) for x in result.x],  # same order as the names
    "qaoa_cut": qaoa_cut,
    "true_best_cut": best,
    "p_optimal_cut_sampled": round(p_opt, 6),
}
(RESULTS / "qaoa_result.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print("Wrote", RESULTS / "qaoa_result.json")
