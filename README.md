# qs: quantum simulator

Own statevector quantum simulator, built in three phases.

1. CPU statevector simulator: C++17 core, pybind11 bindings, NumPy oracle (this folder).
2. Visual frontend: Next.js, C++ core compiled to WASM.
3. GPU: CUDA-Q benchmark (CPU vs NVIDIA target) with the own simulator as a third column.

## Convention

Qubit 0 is the least significant bit of the amplitude index.

## Build and test (macOS / Linux)

```
source .venv/bin/activate
pip install -r requirements.txt
make test
```

`make test` configures CMake, builds the `qsim` Python module into `python/`, and runs pytest.
