# QAOA max-cut, and my simulator checked against Qiskit Aer

- **QAOA** (2 layers, on Aer) finds the best cut, 5 of 6 edges, on a 5-node graph: about 40% of 10,000 samples are optimal cuts (median over 20 seeds; 53.2% at the default seed 42), against 12.5% (4 of 32) for random guessing.
- **Accuracy:** my C++ simulator (`qsim`) and Aer agree to at most **2.2e-16** in every probability, on 7 circuits up to 18 qubits, including the QAOA circuit.
- **Speed** (GHZ, Apple M5 Pro, 18 threads each): qsim is faster at 4-15 qubits (108x at 4) and at 19-20 (1.24x at 20); **Aer is faster at 16-18** (1.6x at 17).

## The QAOA run

`maxcut_qaoa.py` follows IBM's QAOA tutorial, with two changes: it runs on the local
Aer simulator instead of IBM hardware, and it uses no error mitigation.

Graph: edges (0,1), (0,2), (0,4), (1,2), (2,3), (3,4), all weight 1.

![graph](results/qaoa_graph.png)

The ansatz is `QAOAAnsatz(cost_hamiltonian, reps=2)`: 4 angles (β[0], β[1], γ[0], γ[1]),
optimised with COBYLA. The cost is the Aer Estimator's value of the cost Hamiltonian.

![circuit](results/qaoa_circuit.png)
![convergence](results/qaoa_convergence.png)

The optimised circuit is sampled 10,000 times. The four tallest bars (hotpink) are the
four optimal splits, each cutting 5 edges. Bitstrings are printed Qiskit-style, node 0 last.

![distribution](results/qaoa_distribution.png)

Results at the default seed 42:

| | value |
|---|---:|
| QAOA cut (most likely bitstring) | 5 |
| True best cut (brute force over all 32 splits) | 5 |
| Probability of an optimal cut, sampled (10,000 shots) | 0.5321 |
| Probability of an optimal cut, exact (both simulators) | 0.531291 |

The angles, edges, Hamiltonian offset (-3.0) and these numbers are saved in
`results/qaoa_result.json`.

**The result depends on the seed.** The circuit still has its measurements when it goes to
the Estimator, so Aer estimates the cost from 1024 shots, and that noise steers COBYLA. All
seeds are fixed (`--seed`, default 42), so a run repeats exactly. Across seeds 0-19 the
most likely bitstring was an optimal cut in 16 of 20 runs (cut 4 in the other 4), and the
sampled probability of an optimal cut ranged from 0.347 to 0.458, median 0.405. Seed 42,
chosen before looking, is above that range, so read 0.405 as the typical value. To reproduce
the spread:

```
for s in $(seq 0 19); do python maxcut_qaoa.py --seed $s | tail -4; done
```

## Same circuits on my simulator and on Aer

`compare_simulators.py` runs each circuit on both simulators as an exact statevector,
with no sampling, and compares the full probability vectors. Pass: max difference < 1e-6.

The QAOA circuit is built without measurements, given the saved angles, and decomposed with
a Qiskit pass manager (basis h, rx, ry, rz, cx; no coupling map) into 24 cx, 12 rz, 10 rx
and 5 h. A short translator turns that into a `qsim.Circuit`. Both simulators run the
same decomposed circuit.

| circuit | qubits | max \|p_qsim - p_aer\| | passed |
|---|---:|---:|---|
| bell | 2 | 2.220e-16 | yes |
| asymmetric | 4 | 1.110e-16 | yes |
| ghz_3 | 3 | 2.220e-16 | yes |
| ghz_5 | 5 | 2.220e-16 | yes |
| ghz_8 | 8 | 2.220e-16 | yes |
| ghz_18 | 18 | 2.220e-16 | yes |
| qaoa_maxcut | 5 | 1.388e-16 | yes |

- **asymmetric** puts a different gate on each qubit. If one simulator had the qubit order
  reversed, its probabilities would differ by 0.349 (a test checks this).
- **ghz_18** is above 17 qubits, where qsim runs its gates on OpenMP threads.
- Both simulators use qubit 0 = least significant bit, so no reordering is needed.
- For QAOA the exact probability of an optimal cut is 0.531291 on both. The 0.5321 above is
  that value plus sampling noise from 10,000 shots.

## Timing

`time_simulators.py` times GHZ circuits from 4 to 20 qubits: 1 warm-up, then the median of
7 runs, using `time.perf_counter`. The timer covers running the prepared circuit and getting
the final statevector as a NumPy array; building the circuit is not timed. For Aer
that includes its per-call overhead (job and result objects).

Machine: Apple M5 Pro (18 cores), macOS. qsim: 18 OpenMP threads (`OMP_NUM_THREADS` unset),
used from 17 qubits up. Aer: 18 threads, used from 14 qubits up (its
`statevector_parallel_threshold`). Each simulator is timed in its own process (see below).

![timing](results/timing.png)

| qubits | qsim (ms) | Aer (ms) | faster |
|---:|---:|---:|---|
| 4 | 0.0011 | 0.121 | qsim, 108x |
| 8 | 0.0025 | 0.100 | qsim, 40x |
| 12 | 0.032 | 0.146 | qsim, 4.6x |
| 14 | 0.141 | 0.233 | qsim, 1.65x |
| 15 | 0.305 | 0.378 | qsim, 1.24x |
| 16 | 0.647 | 0.497 | **Aer, 1.3x** |
| 17 | 1.127 | 0.711 | **Aer, 1.6x** |
| 18 | 1.432 | 1.284 | **Aer, 1.1x** |
| 19 | 2.079 | 2.242 | qsim, 1.08x |
| 20 | 3.582 | 4.453 | qsim, 1.24x |

All sizes are in `results/timing.csv`. A second run gave the same winner at every size.

- Aer's time is flat at about 0.1 ms from 4 to 11 qubits: that is per-call overhead, not
  simulation. qsim's large lead at small sizes is mostly that overhead.
- At 16 qubits Aer already uses threads and qsim does not. Aer stays ahead up to 18.
- At 19-20 qubits qsim is ahead by 8-24%. This says nothing about sizes beyond 20.

### Two OpenMP runtimes

On macOS, qsim links Homebrew's `libomp` and the Aer wheel ships its own copy. If Aer is
imported first, both copies load, and qsim crashes with a segfault at its first threaded
gate (17+ qubits). If qsim is imported first, Aer reuses qsim's copy and nothing crashes,
so `compare_simulators.py` imports qsim first. Sharing Homebrew's copy made Aer about 2x
slower at 16-18 qubits in a test run, so the timing runs each simulator in its own process.

## Run it

From a fresh clone, Python 3.12 (the pinned packages have no 3.15 wheels). First build the
simulator as in the [root README](../../README.md); this puts the `qsim` module in `python/`:

```
git clone https://github.com/nitika888/quantum-simulator.git
cd quantum-simulator
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
make test
deactivate
```

Then this example, in its own venv:

```
cd examples/qaoa
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python maxcut_qaoa.py          # QAOA, plots, results/qaoa_result.json
python compare_simulators.py   # results/comparison.csv (needs qaoa_result.json)
python time_simulators.py      # results/timing.csv, results/timing.png
pytest                         # tests/test_compare.py
```

The scripts find qsim by adding `<repo>/python` to `sys.path`, worked out from their own
location, so nothing needs installing. `pytest` here uses this folder's `pytest.ini`; the
repo's root tests do not collect `examples/`.

## Limits

- Ideal, noise-free simulation. Real hardware would add noise; that is what the IBM tutorial's
  error mitigation is for, and it is not used here.
- A 5-node graph and 2 QAOA layers. Brute force solves this instantly; QAOA is not proven to
  beat classical methods for max-cut.
- The algorithm is the IBM tutorial's QAOA, adapted to run on Aer.
- The QAOA numbers depend on the seed (see above).
- CPU only, one machine, GHZ circuits only, up to 20 qubits. GHZ has n gates, so the timing
  mostly measures per-gate passes over the state and per-call overhead.