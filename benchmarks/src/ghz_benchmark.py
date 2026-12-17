"""GHZ statevector benchmark: own simulator (CPU) vs CUDA-Q CPU vs CUDA-Q GPU.

Columns (all fp64 / complex128 unless labelled):
  own-cpu      the repo's C++ simulator, OpenMP with every thread it starts
  own-cpu-1t   the same, pinned to 1 thread (qpp-cpu runs single-threaded,
               so this is the like-for-like CPU comparison)
  cudaq-cpu    CUDA-Q `qpp-cpu` target
  cudaq-gpu    CUDA-Q `nvidia` target, option fp64 (plus fp32 with --include-fp32)

What is timed: building and simulating the full statevector from |0..0>
(own: `Circuit.simulate()`; CUDA-Q: `cudaq.get_state` + reading one amplitude,
which forces GPU work to finish). No sampling, no copy of the state to NumPy.

Each backend runs in its own subprocess, so OMP_NUM_THREADS can differ per
backend and a crash or out-of-memory kill in one backend cannot take the others
down. Before every n the worker checks for 1.5x the statevector size in free
RAM (CPU) or VRAM (GPU) and skips what does not fit.

    python src/ghz_benchmark.py                   # n = 20..30, writes results/
    python src/ghz_benchmark.py --quick           # n = 20..21, < 2 min on CPU
    python src/ghz_benchmark.py --plot-only       # redraw from the CSV
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import resource
import statistics
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

import hardware
from own_sim import build_info, load_qsim

BENCH_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = BENCH_DIR / "results"
CSV_NAME = "ghz_benchmark.csv"
CROSSVAL_CSV_NAME = "ghz_crossval.csv"
HARDWARE_JSON_NAME = "ghz_hardware.json"
PLOT_NAME = "ghz_benchmark.png"

STATE_TOL = 1e-10
CROSSVAL_GHZ_N = (2, 3, 5, 8, 12)
CROSSVAL_ASYM_N = (3, 4, 6, 9)

Op = tuple[str, tuple[int, ...], tuple[float, ...]]


# --------------------------------------------------------------------------- #
# Circuits, defined once as op lists and built for each simulator
# --------------------------------------------------------------------------- #

def ghz_ops(n: int) -> list[Op]:
    """H on qubit 0, then CNOT(i, i+1) down the chain."""
    if n < 1:
        raise ValueError("GHZ needs at least one qubit")
    return [("h", (0,), ())] + [("cx", (i, i + 1), ()) for i in range(n - 1)]


def asymmetric_ops(n: int) -> list[Op]:
    """A small circuit whose output changes if the qubit order is reversed.

    GHZ is symmetric under reversing the qubits (|0..0> + |1..1>), so it cannot
    catch an endianness bug. This one puts different single-qubit rotations on
    different qubits and uses CNOTs in both directions.
    """
    if n < 3:
        raise ValueError("the asymmetric circuit needs at least 3 qubits")
    ops: list[Op] = [
        ("x", (0,), ()),
        ("ry", (1,), (0.3,)),
        ("h", (2,), ()),
        ("cx", (0, n - 1), ()),
        ("rz", (1,), (0.7,)),
        ("t", (2,), ()),
        ("cx", (2, 1), ()),
        ("rx", (n - 1,), (1.1,)),
        ("s", (0,), ()),
    ]
    for k in range(3, n):
        ops.append(("ry", (k,), (0.1 * k,)))
        ops.append(("cx", (k - 1, k), ()))
    return ops


def own_circuit(n: int, ops: Sequence[Op]):
    """The op list as a `qsim.Circuit` (argument order: qubits, then angles)."""
    qsim = load_qsim()
    c = qsim.Circuit(n)
    for gate, qubits, params in ops:
        getattr(c, gate)(*qubits, *params)
    return c


def reference_statevector(n: int, ops: Sequence[Op]) -> np.ndarray:
    """Independent NumPy oracle (the repo's `qsim_ref`, full Kronecker matrices)."""
    load_qsim()  # puts <repo>/python on sys.path
    import qsim_ref as ref

    fixed = {"h": ref.H, "x": ref.X, "y": ref.Y, "z": ref.Z, "s": ref.S, "t": ref.T}
    rot = {"rx": ref.rx, "ry": ref.ry, "rz": ref.rz}
    psi = ref.zero_state(n)
    for gate, qubits, params in ops:
        if gate in fixed:
            psi = ref.apply_1q(psi, n, qubits[0], fixed[gate])
        elif gate in rot:
            psi = ref.apply_1q(psi, n, qubits[0], rot[gate](*params))
        elif gate in ("cx", "cz"):
            psi = ref.apply_controlled_1q(psi, n, qubits[0], qubits[1],
                                          ref.X if gate == "cx" else ref.Z)
        else:
            raise ValueError(f"oracle has no gate {gate!r}")
    return psi


def max_diff_up_to_global_phase(a: np.ndarray, b: np.ndarray) -> float:
    """max |a e^{i phi} - b| with phi chosen to align a with b.

    Two statevectors that differ only by a global phase describe the same
    physical state; the phase is taken from their overlap <a|b>.
    """
    a = np.asarray(a, dtype=np.complex128)
    b = np.asarray(b, dtype=np.complex128)
    if a.shape != b.shape:
        return math.inf
    overlap = np.vdot(a, b)
    phase = overlap / abs(overlap) if abs(overlap) > 1e-300 else 1.0
    return float(np.max(np.abs(a * phase - b)))


# --------------------------------------------------------------------------- #
# Backends
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Backend:
    key: str        # CLI / worker id
    name: str       # CSV `backend` column
    precision: str  # fp64 | fp32
    device: str     # cpu | gpu
    engine: str     # own | cudaq
    label: str
    env: dict = field(default_factory=dict)


BACKENDS: dict[str, Backend] = {b.key: b for b in (
    Backend("own-cpu", "own-cpu", "fp64", "cpu", "own", "Own simulator, CPU (all threads)"),
    Backend("own-cpu-1t", "own-cpu-1t", "fp64", "cpu", "own", "Own simulator, CPU (1 thread)",
            {"OMP_NUM_THREADS": "1"}),
    Backend("cudaq-cpu", "cudaq-cpu", "fp64", "cpu", "cudaq", "CUDA-Q qpp-cpu"),
    Backend("cudaq-gpu", "cudaq-gpu", "fp64", "gpu", "cudaq", "CUDA-Q nvidia (GPU)"),
    Backend("cudaq-gpu-fp32", "cudaq-gpu", "fp32", "gpu", "cudaq", "CUDA-Q nvidia (GPU, fp32)"),
)}


def cudaq_installed() -> bool:
    try:
        import cudaq  # noqa: F401
    except ImportError:
        return False
    return True


def gpu_available() -> bool:
    """An NVIDIA GPU is visible and CUDA-Q can target it."""
    if not hardware.nvidia_gpus() or not cudaq_installed():
        return False
    import cudaq_backend
    return cudaq_backend.gpu_target_available()


def available_backends(include_fp32: bool = False, single_thread: bool = True,
                       log: Callable[[str], None] = print) -> list[Backend]:
    keys = ["own-cpu"] + (["own-cpu-1t"] if single_thread else [])
    if cudaq_installed():
        keys.append("cudaq-cpu")
        if gpu_available():
            keys.append("cudaq-gpu")
            if include_fp32:
                keys.append("cudaq-gpu-fp32")
        else:
            log("No NVIDIA GPU / CUDA-Q 'nvidia' target here: skipping the CUDA-Q GPU column. "
                "Run notebooks/colab_quickstart.ipynb on a GPU runtime for it.")
    else:
        log("CUDA-Q is not installed: skipping the CUDA-Q columns "
            "(pip install -r benchmarks/requirements.txt).")
    return [BACKENDS[k] for k in keys]


def statevector(backend: Backend, n: int, ops: Sequence[Op]) -> np.ndarray:
    """Full statevector of `ops` on `backend`, as complex128 NumPy."""
    if backend.engine == "own":
        return np.asarray(own_circuit(n, ops).simulate().amplitudes())
    import cudaq_backend
    cudaq_backend.set_target(backend.device, backend.precision)
    return cudaq_backend.statevector(cudaq_backend.kernel_from_ops(n, ops))


# --------------------------------------------------------------------------- #
# Cross-validation
# --------------------------------------------------------------------------- #

@dataclass
class CrossCheck:
    circuit: str
    n: int
    backend: str
    precision: str
    dtype: str
    max_diff_vs_reference: float
    passed: bool


def cross_validate(backends: Sequence[Backend], tol: float = STATE_TOL) -> list[CrossCheck]:
    """Compare every backend's full statevector with the NumPy oracle.

    All columns agreeing with one oracle means they agree with each other.
    fp32 columns are held to a looser 1e-5 and labelled as such.
    """
    checks: list[CrossCheck] = []
    cases = [("ghz", n, ghz_ops(n)) for n in CROSSVAL_GHZ_N]
    cases += [("asymmetric", n, asymmetric_ops(n)) for n in CROSSVAL_ASYM_N]
    for circuit, n, ops in cases:
        ref = reference_statevector(n, ops)
        for b in backends:
            psi = statevector(b, n, ops)
            diff = max_diff_up_to_global_phase(psi, ref)
            limit = tol if b.precision == "fp64" else 1e-5
            dtype_ok = psi.dtype == np.complex128 if b.precision == "fp64" else True
            checks.append(CrossCheck(circuit, n, b.name, b.precision, str(psi.dtype), diff,
                                     bool(diff <= limit and dtype_ok)))
    return checks


# --------------------------------------------------------------------------- #
# Timing worker (runs inside a subprocess per backend)
# --------------------------------------------------------------------------- #

@dataclass
class Row:
    backend: str
    precision: str
    n: int
    median_s: float | None
    std_s: float | None
    est_mem_gb: float
    runs: int
    threads: int | None
    cpu_util: float | None   # process CPU time / wall time over the timed runs
    free_mem_gb: float | None
    status: str              # ok | skipped_memory | skipped_time_limit | error
    note: str = ""
    machine: str = ""


def predict_next_seconds(history: Sequence[tuple[int, float]], n_next: int) -> float:
    """Predict the median runtime at `n_next` qubits from earlier (n, median_s) points.

    Used to stop a slow backend *before* it starts a size that would blow past
    --time-limit (a statevector simulation doubles in memory, and roughly in
    time, with every qubit). `history` is in increasing n and may be empty.
    Return 0.0 when there is nothing to extrapolate from.
    """
    if not history:
        return 0.0

    n_last, t_last = history[-1]
    ratio = 2.0  # statevector doubles per extra qubit

    if len(history) >= 2:
        n_prev, t_prev = history[-2]
        if t_prev > 0:
            per_qubit = (t_last / t_prev) ** (1 / (n_last - n_prev))
            ratio = max(per_qubit, 2.0)

    return t_last * ratio ** (n_next - n_last)


def _make_runner(backend: Backend, n: int) -> tuple[Callable[[], object], int | None]:
    """A zero-argument function that simulates GHZ(n) and returns the state."""
    if backend.engine == "own":
        circuit = own_circuit(n, ghz_ops(n))  # built outside the timed region
        return circuit.simulate, build_info()["threads"]
    import cudaq_backend
    return (lambda: cudaq_backend.simulate_and_sync(cudaq_backend.ghz, n, n)), None


def run_worker(backend: Backend, ns: Sequence[int], runs: int, warmup: int,
               time_limit: float, headroom: float = hardware.HEADROOM) -> Iterator[Row]:
    """Time GHZ(n) for each n on one backend, yielding one Row per n."""
    if backend.engine == "cudaq":
        import cudaq_backend
        cudaq_backend.set_target(backend.device, backend.precision)
    history: list[tuple[int, float]] = []
    stop_reason = ""
    for n in ns:
        mem = hardware.est_mem_gb(n, backend.precision)
        free = (hardware.free_vram_bytes(0) if backend.device == "gpu"
                else hardware.free_ram_bytes())
        free_gb = None if free is None else round(free / 1e9, 2)
        base = dict(backend=backend.name, precision=backend.precision, n=n, est_mem_gb=mem,
                    free_mem_gb=free_gb, machine=hardware.machine_label())
        if stop_reason:
            yield Row(**base, median_s=None, std_s=None, runs=0, threads=None, cpu_util=None,
                      status="skipped_time_limit", note=stop_reason)
            continue
        if not hardware.fits(n, free, backend.precision, headroom):
            need = hardware.required_bytes(n, backend.precision, headroom) / 1e9
            yield Row(**base, median_s=None, std_s=None, runs=0, threads=None, cpu_util=None,
                      status="skipped_memory",
                      note=f"needs {need:.1f} GB free {'VRAM' if backend.device == 'gpu' else 'RAM'}, "
                           f"had {free_gb} GB")
            continue
        predicted = predict_next_seconds(history, n)
        if predicted > time_limit:
            stop_reason = f"predicted {predicted:.0f} s per run > --time-limit {time_limit:g} s"
            yield Row(**base, median_s=None, std_s=None, runs=0, threads=None, cpu_util=None,
                      status="skipped_time_limit", note=stop_reason)
            continue

        run, threads = _make_runner(backend, n)
        for _ in range(warmup):
            del_state = run()
            del del_state
        gc.collect()
        times = []
        r0 = resource.getrusage(resource.RUSAGE_SELF)
        for _ in range(runs):
            t0 = time.perf_counter()
            state = run()
            times.append(time.perf_counter() - t0)
            del state
        r1 = resource.getrusage(resource.RUSAGE_SELF)
        gc.collect()
        cpu = (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)
        median = statistics.median(times)
        std = statistics.stdev(times) if len(times) > 1 else 0.0
        history.append((n, median))
        yield Row(**base, median_s=median, std_s=std, runs=runs, threads=threads,
                  cpu_util=round(cpu / sum(times), 2), status="ok")


def _worker_main(args: argparse.Namespace) -> int:
    backend = BACKENDS[args.worker]
    for row in run_worker(backend, range(args.min_qubits, args.max_qubits + 1), args.runs,
                          args.warmup, args.time_limit):
        print("RESULT " + json.dumps(asdict(row)), flush=True)
    return 0


# --------------------------------------------------------------------------- #
# Orchestrator
# --------------------------------------------------------------------------- #

def run_backend_subprocess(backend: Backend, args: argparse.Namespace,
                           log: Callable[[str], None] = print) -> list[Row]:
    """Run one backend's worker in a fresh Python process and collect its rows."""
    cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", backend.key,
           "--min-qubits", str(args.min_qubits), "--max-qubits", str(args.max_qubits),
           "--runs", str(args.runs), "--warmup", str(args.warmup),
           "--time-limit", str(args.time_limit)]
    env = {**os.environ, **backend.env}
    rows: list[Row] = []
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, env=env) as proc:
        for line in proc.stdout:
            if not line.startswith("RESULT "):
                continue
            row = Row(**json.loads(line[len("RESULT "):]))
            rows.append(row)
            if row.status == "ok":
                log(f"  {backend.label:<34} n={row.n:2d}  median {row.median_s:9.4f} s  "
                    f"std {row.std_s:.4f}  threads={row.threads}  cpu/wall={row.cpu_util}")
            else:
                log(f"  {backend.label:<34} n={row.n:2d}  {row.status}: {row.note}")
    if proc.returncode != 0:
        done = {r.n for r in rows}
        crashed_at = min((n for n in range(args.min_qubits, args.max_qubits + 1) if n not in done),
                         default=None)
        log(f"  {backend.label}: worker exited with code {proc.returncode}"
            + (f" at n={crashed_at}" if crashed_at is not None else ""))
        for n in range(args.min_qubits, args.max_qubits + 1):
            if n not in done:
                rows.append(Row(backend.name, backend.precision, n, None, None,
                                hardware.est_mem_gb(n, backend.precision), 0, None, None, None,
                                "error", f"worker exited with code {proc.returncode}",
                                hardware.machine_label()))
    return rows


def write_rows(path: Path, rows: Sequence, columns: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(columns))
        w.writeheader()
        for r in rows:
            d = asdict(r)
            w.writerow({k: ("" if d[k] is None else d[k]) for k in columns})


CSV_COLUMNS = ("backend", "precision", "n", "median_s", "std_s", "est_mem_gb", "runs", "threads",
               "cpu_util", "free_mem_gb", "status", "note", "machine")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--min-qubits", type=int, default=20)
    p.add_argument("--max-qubits", type=int, default=30)
    p.add_argument("--runs", type=int, default=5, help="timed runs per n (after warm-up)")
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--time-limit", type=float, default=60.0,
                   help="seconds per single run; a backend predicted to exceed it stops")
    p.add_argument("--backends", nargs="+", choices=sorted(BACKENDS),
                   help="default: every backend available on this machine")
    p.add_argument("--include-fp32", action="store_true", help="add a labelled fp32 GPU column")
    p.add_argument("--no-single-thread", action="store_true",
                   help="skip the 1-thread own-simulator column")
    p.add_argument("--skip-crossval", action="store_true")
    p.add_argument("--quick", action="store_true", help="n = 20..21, 3 runs (under 2 minutes on CPU)")
    p.add_argument("--out-dir", type=Path, default=None,
                   help="default: results/ (results/quick/ with --quick)")
    p.add_argument("--plot-only", action="store_true", help="redraw the plot from the existing CSV")
    p.add_argument("--worker", choices=sorted(BACKENDS), help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.quick:
        args.max_qubits, args.runs, args.time_limit = min(args.max_qubits, 21), 3, min(args.time_limit, 10.0)
    if args.out_dir is None:
        args.out_dir = RESULTS_DIR / "quick" if args.quick else RESULTS_DIR
    if args.min_qubits > args.max_qubits:
        p.error("--min-qubits must not exceed --max-qubits")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.worker:
        return _worker_main(args)

    import plots
    out: Path = args.out_dir
    if args.plot_only:
        plots.plot_ghz(out / CSV_NAME, out / PLOT_NAME)
        print(f"wrote {out / PLOT_NAME}")
        return 0

    machine = hardware.describe_machine()
    backends = ([BACKENDS[k] for k in args.backends] if args.backends
                else available_backends(args.include_fp32, not args.no_single_thread))
    info = build_info()
    machine["own_simulator"] = info
    if cudaq_installed():
        import cudaq_backend
        machine["cudaq_version"] = cudaq_backend.version()
    print(f"Machine: {machine['machine']}")
    print(f"Own simulator: OpenMP={info['openmp']}, {info['threads']} threads "
          f"(OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS', 'unset')})")
    print(f"Backends: {', '.join(b.label for b in backends)}")

    if not args.skip_crossval:
        checks = cross_validate(backends)
        write_rows(out / CROSSVAL_CSV_NAME, checks, list(CrossCheck.__dataclass_fields__))
        worst = {b.label: max(c.max_diff_vs_reference for c in checks
                              if c.backend == b.name and c.precision == b.precision)
                 for b in backends}
        for label, diff in worst.items():
            print(f"  cross-check {label:<34} max |diff| vs NumPy oracle = {diff:.2e}")
        failed = [c for c in checks if not c.passed]
        if failed:
            print(f"Cross-validation FAILED for {len(failed)} cases, not timing:", failed[:5])
            return 1
        print(f"Cross-validation passed ({len(checks)} statevectors, tol {STATE_TOL:g}).")

    rows: list[Row] = []
    for b in backends:
        print(f"Timing {b.label} ...")
        rows += run_backend_subprocess(b, args)
    write_rows(out / CSV_NAME, rows, CSV_COLUMNS)
    machine["backends"] = {b.name + "/" + b.precision: {"label": b.label, "env": b.env}
                           for b in backends}
    machine["settings"] = {k: v for k, v in vars(args).items() if k not in ("out_dir", "worker")}
    (out / HARDWARE_JSON_NAME).write_text(json.dumps(machine, indent=2, default=str) + "\n")
    plots.plot_ghz(out / CSV_NAME, out / PLOT_NAME)
    print(f"wrote {out / CSV_NAME}, {out / HARDWARE_JSON_NAME}, {out / PLOT_NAME}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
