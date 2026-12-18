# qs: quantum simulator

[![CI](https://github.com/nitika888/quantum-simulator/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/nitika888/quantum-simulator/actions/workflows/ci.yml)

A statevector quantum simulator written from scratch in C++17, with Python bindings; its H2 VQE matches FCI to about 1e-14 Ha.\
Build it and run all tests (C++ and Python) with `make test`, after the [Python 3.12 setup](#build-and-test-macos--linux) below.

- H2 VQE on this simulator matches FCI to about 1e-14 Ha
- Cross-checked against NVIDIA CUDA-Q ([benchmarks](benchmarks/README.md))
- QAOA max-cut on Qiskit Aer, and this simulator checked against Aer ([examples/qaoa](examples/qaoa/README.md))
- On 28-qubit GHZ, CUDA-Q on a T4 GPU was 48x faster than this simulator on a 2-vCPU host (fp64).
  Both ran on one Colab VM, but they used different hardware (a GPU against only 2 vCPUs),
  so the 48x is indicative only.

| Phase | Status |
|---|---|
| 1. CPU simulator, NumPy oracle, H2 VQE | Done |
| 2. Visual frontend (Next.js, WASM) | Planned |
| 3. CUDA-Q CPU/GPU benchmarks | Done |

## Convention

Qubit 0 is the least significant bit of the amplitude index.

## Build and test (macOS / Linux)

```
brew install cmake libomp python@3.12  # macOS only
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
make test
```

Use Python 3.12, the version CI tests. The pinned packages have no wheels for newer versions
yet (on Python 3.15, `pip install` fails building `h5py` for pyscf), so if plain `python3` is
newer, create the venv with `python3.12` as above.

`make test` configures CMake, builds the `qsim` Python module into `python/`, and runs pytest.
OpenMP threads are on by default. Without libomp the build falls back to single-threaded
with a CMake warning; `make test OPENMP=OFF` builds single-threaded on purpose.

## H2 VQE validation

`python/h2_vqe.py` runs a variational quantum eigensolver for H2 (STO-3G basis, 0.735 Å)
entirely on this simulator:

- **Hamiltonian:** PySCF Hartree-Fock and molecular integrals, turned into a spin-orbital
  Hamiltonian by OpenFermion (nuclear repulsion included) and mapped to 4 qubits with
  Jordan-Wigner: 15 Pauli strings.
- **Ansatz:** UCCSD (1 single + 1 double excitation, 2 parameters) from Hartree-Fock,
  built as a `qsim.Circuit` of our own gates: each Pauli term exp(iφP) is a basis change,
  a CNOT ladder and an `rz`.
- **Energy:** a weighted sum of `State.expectation()` values, minimised with scipy BFGS.

```
python python/h2_vqe.py
```

| | energy (Ha) |
|---|---:|
| Hartree-Fock (PySCF) | -1.1169989968 |
| Hartree-Fock (this simulator) | -1.1169989968 |
| **VQE (this simulator)** | **-1.1373060358** |
| FCI (PySCF) | -1.1373060358 |

VQE matches FCI to about 1e-14 Ha (floating-point rounding), far inside chemical accuracy
(1.6 mHa). For H2 in this basis the double excitation alone reaches the exact ground state;
the single-excitation parameter optimises to about 0, as symmetry requires.
`tests/test_h2_vqe.py` checks each stage: HF on the simulator reproduces PySCF (qubit and
Pauli ordering), exact diagonalisation of the Pauli strings reproduces FCI, every Pauli
exponential matches `scipy.linalg.expm`, and the VQE energy is within 1.6 mHa of both
exact diagonalisation and FCI.

## Performance

The gate loops (`apply_1q`, `apply_multi_controlled_1q`, `swap`) run on OpenMP threads
for states of at least **2^17 amplitudes (17 qubits)**. Below that, starting the threads
cost more than it saved: 14-15 qubits got up to 3.7x *slower* with 18 threads, and
16 qubits broke even. Each iteration touches its own pair of amplitudes, so the loops
need no locks.

Median time to run a 4n-gate circuit (H, CX chain, RZ, T, one MCZ) on an Apple M5 Pro
(6 performance + 12 efficiency cores, 24 GiB):

| qubits | serial | 6 threads | 18 threads |
|---:|---:|---:|---:|
| 16 | 3.7 ms | 3.9 ms (0.95x) | 4.0 ms (0.91x) |
| 18 | 17.5 ms | 4.8 ms (3.6x) | 5.7 ms (3.1x) |
| 20 | 75 ms | 17 ms (4.5x) | 15 ms (5.1x) |
| 24 | 1.49 s | 0.33 s (4.5x) | 0.20 s (7.4x) |
| 28 | 29.1 s | 7.0 s (4.2x) | 3.6 s (8.1x) |

From about 22 qubits the threaded runs are limited by memory bandwidth (~250 GB/s with
18 threads), not by the CPU. Below the threshold the OpenMP build runs about 5-10% slower
than a build without OpenMP, even though no threads start.

Reproduce (results land in `benchmarks/results/thread_scaling/<label>.json`, with the git commit and the
number of threads that really ran):

```
OMP_NUM_THREADS=6 python benchmarks/src/thread_scaling.py --label omp-6
```

The benchmark caps the size so the state uses at most 25% of RAM (28 qubits = 4 GiB).

## Phase 3: CUDA-Q benchmarks

[`benchmarks/`](benchmarks/README.md) compares this simulator with NVIDIA CUDA-Q on CPU and GPU
(GHZ statevectors, 20-30 qubits) and runs the H2 VQE on both across a bond-length sweep.
It has its own `requirements.txt` and `Makefile`; the core above builds and tests without CUDA-Q.
