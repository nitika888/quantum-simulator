# qs: quantum simulator

Own statevector quantum simulator, built in three phases.

1. CPU statevector simulator: C++17 core, pybind11 bindings, NumPy oracle (this folder).
   **Still to do:** H2 VQE validation (STO-3G, Jordan-Wigner, 4 qubits, UCCSD) on this
   simulator. Not implemented or tested yet.
2. Visual frontend: Next.js, C++ core compiled to WASM.
3. GPU: CUDA-Q benchmark (CPU vs NVIDIA target) with the own simulator as a third column.

## Convention

Qubit 0 is the least significant bit of the amplitude index.

## Build and test (macOS / Linux)

```
brew install libomp        # macOS only: OpenMP runtime (Apple's clang ships without it)
source .venv/bin/activate
pip install -r requirements.txt
make test
```

`make test` configures CMake, builds the `qsim` Python module into `python/`, and runs pytest.
OpenMP threads are on by default. Without libomp the build falls back to single-threaded
with a CMake warning; `make test OPENMP=OFF` builds single-threaded on purpose.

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

Reproduce (results land in `bench/results/<label>.json`, with the git commit and the
number of threads that really ran):

```
OMP_NUM_THREADS=6 python bench/bench.py --label omp-6
```

The benchmark caps the size so the state uses at most 25% of RAM (28 qubits = 4 GiB).
