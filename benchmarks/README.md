# Benchmarks: own simulator vs NVIDIA CUDA-Q (CPU and GPU)

Phase 3 of [qs](../README.md). Compares my own C++ statevector quantum simulator against
NVIDIA's CUDA-Q on CPU and GPU, and runs the same H2 chemistry calculation (VQE) on both.

## Summary

All numbers below come from the CSVs in [`results/`](results/); nothing is hand-entered.

| | Result | Source |
|---|---|---|
| GPU (CUDA-Q `nvidia`, fp64) vs my simulator on the same machine's CPU | **48× faster** at 28 qubits (0.58 s vs 28.0 s, 2 vCPUs) | Colab T4 |
| GPU (CUDA-Q `nvidia`, fp64) vs CUDA-Q CPU (`qpp-cpu`) | **4,521× faster** at 22 qubits, the largest size `qpp-cpu` finished in the time limit (0.011 s vs 49.5 s) | Colab T4 |
| Largest GHZ state on the GPU | **29 qubits** fp64 (8.6 GB) in 1.35 s; 30 qubits needs 25.8 GB of free VRAM (1.5× the state), the T4 has 15 GiB | Colab T4 |
| Largest GHZ state on the CPU | **28 qubits** (4.3 GB statevector) in **0.95 s**, own simulator, 18 threads | Mac |
| Own simulator vs CUDA-Q CPU (`qpp-cpu`), both single-threaded | **173× faster** at 24 qubits (0.26 s vs 45.3 s) | Mac |
| Correctness | every fp64 backend's full statevector, GPU included, matches a NumPy reference to **≤ 2e-16** | Colab T4 and Mac |
| H2 VQE vs exact (FCI), 45 bond lengths | max error **5.3e-11 mHa** (own), **4.3e-10 mHa** (CUDA-Q); the target is < 1.6 mHa | Colab T4 |

**Read this first:**
- **The GPU column is CUDA-Q, not my code.** I wrote the C++ simulator and the VQE. The GPU
  numbers measure NVIDIA's `nvidia` target (cuStateVec).
- **The 48× is against a weak CPU.** The Colab host has 2 vCPUs, and two threads made my
  simulator only 6% faster than one there. On the 18-thread Mac it does 28 qubits in 0.95 s.
  The Mac and the T4 are different machines, so that is not a like-for-like comparison.
- **H2 gets no benefit from a GPU.** It needs 4 qubits, so 16 numbers. One CUDA-Q energy
  evaluation took 17.35 ms on the T4 and 17.37 ms on the CPU target; my simulator took
  0.48 ms on the same machine. That is too little work to pay for a GPU launch.
- The headline plots come from one machine (Colab T4). The Mac results are labelled as Mac results.

## Results

### GHZ statevector benchmark

**Headline: Colab, Intel Xeon @ 2.00 GHz (2 vCPUs) + NVIDIA Tesla T4, all columns on one machine.**

![GHZ benchmark on Colab T4](results/ghz_benchmark.png)

Median of 5 timed runs after 1 warm-up. All columns are complex128 (fp64) except the dashed
fp32 GPU line, which is an extra and is labelled.

| n | own, 2 threads | own, 1 thread | CUDA-Q `qpp-cpu` | CUDA-Q GPU fp64 | GPU vs own (2 threads) | GPU vs `qpp-cpu` |
|---:|---:|---:|---:|---:|---:|---:|
| 20 | 0.064 s | 0.071 s | 10.6 s | 0.0034 s | 19× | 3,161× |
| 22 | 0.315 s | 0.569 s | 49.5 s | 0.0109 s | 29× | 4,521× |
| 24 | 1.40 s | 1.47 s | skipped: predicted 108 s per run > 60 s limit | 0.0345 s | 40× | |
| 26 | 5.87 s | 6.26 s | skipped (time limit) | 0.139 s | 42× | |
| 28 | 28.0 s | 29.6 s | skipped (time limit) | 0.581 s | **48×** | |
| 29 | skipped: needs 12.9 GB free RAM, had 11.9 GB | skipped (memory) | skipped (time limit) | 1.35 s | | |
| 30 | skipped (memory) | skipped (memory) | skipped (time limit) | skipped: needs 25.8 GB free VRAM, had 15.4 GB | | |

The fp32 GPU run (an extra, not part of the comparison) reached 30 qubits in 1.00 s. Its
statevectors match the reference to ≤ 4.6e-8, as expected for single precision.

Full table: [`results/ghz_benchmark.csv`](results/ghz_benchmark.csv).
Hardware and settings: [`results/ghz_hardware.json`](results/ghz_hardware.json).

On Colab, `qpp-cpu` used about 1.7 of the 2 vCPUs (process CPU time / wall time), unlike on
the Mac, where it used one. Against my simulator's 2-thread column it is 157× slower at n = 22.
The 1-thread value at n = 22 (0.569 s) is noisier than its neighbours (standard deviation 0.10 s).

**Mac results** (Apple M5 Pro, 18 logical CPUs, 24 GiB RAM, no NVIDIA GPU, commit `00d3f83`):

![GHZ benchmark on the Mac](results/mac/ghz_benchmark.png)

Median of 5 timed runs after 1 warm-up, complex128 everywhere.

| n | own, 18 threads | own, 1 thread | CUDA-Q `qpp-cpu` (1 thread) |
|---:|---:|---:|---:|
| 20 | 0.0026 s | 0.0138 s | 2.00 s |
| 24 | 0.0420 s | 0.263 s | 45.3 s |
| 25 | 0.0839 s | 0.555 s | skipped: predicted 95 s per run > 60 s limit |
| 28 | 0.954 s | 5.10 s | skipped (time limit) |
| 29-30 | skipped: needs 12.9 GB free RAM (1.5× the state), had 10.7 GB | skipped (memory) | skipped (time limit) |

Full table: [`results/mac/ghz_benchmark.csv`](results/mac/ghz_benchmark.csv).
Hardware and settings: [`results/mac/ghz_hardware.json`](results/mac/ghz_hardware.json).

**About the thread counts.** `qpp-cpu` used one core on this machine: process CPU time / wall
time = 1.0 with any `OMP_NUM_THREADS`. So the fair CPU comparison is the **1-thread** column:
173× at n = 24. With all 18 threads my simulator is a further 5.3× faster at 28 qubits,
where it is limited by memory bandwidth.

### H2 potential energy curve

![H2 potential energy curve](results/h2_pes.png)

Run on Colab (CUDA-Q on its CPU target, since H2 gains nothing from the GPU). The Mac run
gives the same curve, with max errors of 1.2e-10 mHa (own) and 7.4e-10 mHa (CUDA-Q):
[`results/mac/`](results/mac/).

- Both simulators land on the exact (FCI) curve at all 45 bond lengths from 0.30 to 2.50 Å.
  The lower panel shows the error on a log scale. Every point sits about 10 orders of
  magnitude inside the 1.6 mHa "chemical accuracy" band.
- FCI minimum: **−1.137306 Ha at 0.7349 Å**. Hartree-Fock misses 20.3 mHa of energy at
  0.735 Å and 233 mHa at 2.50 Å.
- At large R the curve approaches **2 × E(H atom) = −0.933164 Ha**. That is the STO-3G
  unrestricted Hartree-Fock energy of a hydrogen atom (−0.466582 Ha), not the exact −0.5 Ha,
  because a minimal basis cannot represent the atom exactly.
- Data: [`results/h2_pes.csv`](results/h2_pes.csv); run details in
  [`results/h2_meta.json`](results/h2_meta.json); time per energy evaluation in
  [`results/h2_timing.csv`](results/h2_timing.csv).

![H2 VQE convergence at 0.735 Å](results/h2_convergence.png)

At 0.735 Å, starting from Hartree-Fock, both optimisations go below 1.6 mHa after one BFGS
iteration and finish at 2e-12 mHa (own, 4 iterations, 21 energy evaluations) and 2e-11 mHa
(CUDA-Q, 3 iterations, 16 evaluations). The Mac run takes the same numbers of iterations and
evaluations.

## Why this is hard

- **Memory doubles with every qubit.** n qubits need 2^n complex numbers of 16 bytes: 28 qubits
  is 4.3 GB, 30 qubits 17.2 GB. That is more than this Mac or a T4 (15 GiB) can hold in fp64.
  The benchmark checks for 1.5× the state in free RAM or VRAM before each size, and records
  a skip instead of crashing.
- **Every gate touches every amplitude.** Speed is about streaming memory: one thread runs out
  of compute, and many threads run out of memory bandwidth. That is the case for GPUs, whose
  memory is much faster: on Colab the T4 ran the 28-qubit GHZ circuit 48× faster than the host's CPUs.
- **Two simulators can disagree silently.** The order of qubits in a statevector is a
  convention: here qubit 0 is the least significant bit. GHZ looks the same in either order,
  so the benchmark also checks an asymmetric circuit whose state changes when the order is
  reversed. All backends agree with an independent NumPy reference to ≤ 2e-16, up to a global
  phase.
- **Fair timing.** Only the simulation is timed (`Circuit.simulate()` / `cudaq.get_state`),
  not sampling or copying the state into Python. GPU work is forced to finish before the clock
  stops. Precision is checked at runtime, so an fp32 fallback cannot end up in an fp64 column.

## How VQE works

The variational quantum eigensolver finds a molecule's lowest energy with a short quantum
circuit and a classical optimiser:

1. **Hamiltonian.** PySCF computes the H2 molecular integrals in the STO-3G basis. OpenFermion
   turns them into a qubit operator with the Jordan-Wigner mapping: 4 qubits and 15 Pauli
   terms, including the constant. Both simulators get this same list of terms.
2. **Ansatz.** Start from the Hartree-Fock state |0011⟩ and apply UCCSD (unitary coupled
   cluster with single and double excitations), with a few angles θ.
   My simulator uses OpenFermion's spin-adapted UCCSD (2 angles) built from my own gates.
   CUDA-Q uses its `cudaq.kernels.uccsd` (3 angles: separate spin-up and spin-down singles).
   Both contain the double excitation that makes UCCSD exact for H2 in this basis.
3. **Energy.** E(θ) = Σ cᵢ ⟨ψ(θ)|Pᵢ|ψ(θ)⟩. My simulator uses its own `State.expectation`;
   CUDA-Q uses `cudaq.observe`.
4. **Optimise.** scipy BFGS (gtol 1e-6, finite-difference gradients), the same settings and
   code path for both. Each bond length starts from the previous optimum (warm start).

## Hardware used

| | Mac (development) | Colab (headline) |
|---|---|---|
| CPU | Apple M5 Pro, 18 logical CPUs (6 performance + 12 efficiency) | Intel Xeon @ 2.00 GHz, 2 logical CPUs |
| RAM | 24 GiB | 13.6 GB |
| GPU | none (CUDA-Q GPU column skipped with a message) | NVIDIA Tesla T4, 15 GiB, driver 580.82.07 |
| Software | macOS 26.7, Python 3.12, CUDA-Q 0.17.0 (CPU build) | Linux 6.6, Python 3.13.18, CUDA-Q 0.17.0 (CUDA build) |
| Commit | `00d3f83` | not recorded: the uploaded zip has no `.git` |

Each run writes the exact hardware, thread counts, versions and git commit to
`ghz_hardware.json` and `h2_meta.json`.

## Reproduce

Needs Python 3.12 (macOS: `brew install cmake libomp python@3.12`). `make install` creates
`.venv` with `python3.12`, not plain `python3`, because CUDA-Q 0.17.0 has no wheels for newer
versions such as 3.15. If an existing `.venv` uses another version, it stops and says so.
`make install PY_VERSION=3.13` picks another version (Colab ran 3.13 without a venv).

```bash
cd benchmarks
make install        # .venv with Python 3.12, pinned requirements.txt, builds the core qsim module
make test           # 58 tests: statevectors, qubit order, 15 terms, VQE at 0.735 Å, memory, notebook
make quick          # small version of everything, about 30 s on the Mac
make all OUT=results/mac   # full run on a Mac (minutes; the qpp-cpu column takes most of it)
make plots OUT=results/mac # redraw plots from the CSVs
```

**GPU (headline):** open [`notebooks/colab_quickstart.ipynb`](notebooks/colab_quickstart.ipynb)
in Colab with a T4 runtime and upload a zip of this repo (no tokens). It installs the pinned
versions, builds the simulator, runs the tests and the full benchmark, and downloads
`benchmark_results.zip` for `benchmarks/results/`.

CLI options: `python src/ghz_benchmark.py --help` (`--max-qubits`, `--time-limit`,
`--include-fp32`, `--quick`, ...) and `python src/h2_vqe.py --help`.

## Layout

| Path | What it is |
|---|---|
| `src/ghz_benchmark.py` | GHZ circuits, cross-validation, one timing subprocess per backend, CSV |
| `src/h2_vqe.py` | H2 Hamiltonian, both VQEs, bond-length sweep, FCI/HF/H-atom references |
| `src/cudaq_backend.py` | CUDA-Q kernels, target and precision selection, Pauli-sum conversion |
| `src/own_sim.py` | imports the core `qsim` module and the phase 1 VQE without modifying them |
| `src/hardware.py` | free RAM/VRAM, GPU detection, memory estimator, machine description |
| `src/plots.py`, `src/summarize.py` | plots and headline numbers, from the CSVs only |
| `src/thread_scaling.py` | OpenMP thread scaling of my simulator alone (root README's Performance table); results in `results/thread_scaling/` |
| `tests/` | pytest suite (CUDA-Q tests skip if it is not installed; GPU tests need a GPU) |

## Limitations

- **One GPU, one session.** The GPU numbers come from a single Colab T4 session. Colab
  machines are shared and vary, so another session can give different times. The Colab
  results do not record a git commit, because the uploaded zip contains no `.git`.
- **A weak CPU host on Colab.** Its 2 vCPUs make the GPU-vs-own-simulator ratio (48×) larger
  than it would be against a workstation CPU. No cross-machine ratio is quoted here.
- **One circuit family.** GHZ is H plus a chain of CNOTs: n gates, nearly all controlled-X.
  Other circuits (deep random layers, many rotations) could rank the simulators differently.
- **`qpp-cpu` is not CUDA-Q's fast path.** It is CUDA-Q's CPU reference target. It ran on
  one thread on the Mac and on about 1.7 of 2 vCPUs on Colab. NVIDIA's performance path is
  its GPU target. The 173× and 4,521× figures compare against `qpp-cpu` only, not against
  CUDA-Q in general.
- **Timing is in-process wall time** on a shared desktop. The standard deviations in the CSV
  show the spread; the Mac's free memory also changed between runs, which is why n = 29
  was skipped.
- **H2 is tiny.** 4 qubits cannot show any parallel speed-up. The VQE part is for
  correctness: the same Hamiltonian, the same optimiser, two independent simulators.
- **Different UCCSD parametrisations** (2 vs 3 angles), so the optimiser paths differ slightly.
  Both reach FCI.

## Résumé bullet

> Built a C++17/OpenMP statevector quantum simulator with Python (pybind11) bindings, and a
> UCCSD VQE for H2 that matches exact FCI to 1e-10 mHa across 45 bond lengths. Benchmarked it
> against NVIDIA CUDA-Q: identical statevectors (≤ 2e-16), 28-qubit simulation in 0.95 s on an
> Apple M5 Pro, and 173× faster than CUDA-Q's CPU target (qpp-cpu) at 24 qubits, both
> single-threaded. On an NVIDIA T4, CUDA-Q's `nvidia` GPU backend was 48× faster than my
> simulator on the same Colab machine's 2 vCPUs at 28 qubits, and 4,500× faster than qpp-cpu
> at 22 qubits.

What I wrote: the C++ simulator, its OpenMP kernels and bindings, the VQE, and this
benchmark harness. What CUDA-Q provides: the GPU acceleration, `qpp-cpu`, and its UCCSD kernel.
