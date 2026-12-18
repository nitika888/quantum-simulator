"""Time the same circuit on 10 qubits and up, and save the results.

Usage (from the repo root, after `make build`):

    python benchmarks/src/thread_scaling.py --label baseline
    OMP_NUM_THREADS=6 python benchmarks/src/thread_scaling.py --label omp-6

Each size runs the same pattern of gates (see build_circuit), several times;
the median time is reported. The main number to compare is
"ns per amplitude per gate": time / (gates * 2^n). It stays roughly flat while
the CPU is the limit and rises once memory bandwidth becomes the limit.

Only circuit.run(state) is timed. The state is created beforehand, and
amplitudes() is never called, because that would copy the whole state into
Python (4 GiB at 28 qubits).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # benchmarks/src/ -> repo root
sys.path.insert(0, str(ROOT / "python"))

import qsim  # noqa: E402

BYTES_PER_AMPLITUDE = 16  # complex128
RAM_FRACTION = 0.25       # the state may use at most this share of RAM
HARD_MAX_QUBITS = 28      # 4 GiB state; never go above without --max-qubits


def total_ram_bytes() -> int:
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


def ram_capped_max_qubits(ram: int) -> int:
    """Largest n whose state fits in RAM_FRACTION of RAM."""
    n = 1
    while BYTES_PER_AMPLITUDE * 2 ** (n + 1) <= RAM_FRACTION * ram:
        n += 1
    return n


def build_circuit(n: int) -> qsim.Circuit:
    """One layer of each gate kind, so every kernel shows up in the timing:
    H on all (generic 2x2), CX chain (controlled), RZ and T on all (diagonal,
    phase-only), and one MCZ over all qubits (multi-controlled)."""
    c = qsim.Circuit(n)
    for q in range(n):
        c.h(q)
    for q in range(n - 1):
        c.cx(q, q + 1)
    for q in range(n):
        c.rz(q, 0.1 * (q + 1))
    for q in range(n):
        c.t(q)
    c.mcz(list(range(n - 1)), n - 1)
    return c


def repeats_for(n: int) -> int:
    return 3 if n >= 26 else 5


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
            capture_output=True, text=True, check=True,
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def cpu_name() -> str:
    if sys.platform == "darwin":
        try:
            return subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True, text=True, check=True,
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    return platform.processor() or platform.machine()


def time_one_size(n: int) -> dict:
    circ = build_circuit(n)
    state = qsim.State(n)  # allocating also touches every page, so no warm-up
    if n < 24:             # needed for the big sizes; small ones get one anyway
        circ.run(state)
    times = []
    for _ in range(repeats_for(n)):
        t0 = time.perf_counter()
        circ.run(state)
        times.append(time.perf_counter() - t0)
    median = statistics.median(times)
    gates = len(circ)
    return {
        "n_qubits": n,
        "gates": gates,
        "repeats": len(times),
        "times_s": times,
        "median_s": median,
        "ns_per_amp_gate": median / (gates * 2**n) * 1e9,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--label", required=True, help="name for the results file")
    ap.add_argument("--min-qubits", type=int, default=10)
    ap.add_argument("--max-qubits", type=int, default=HARD_MAX_QUBITS)
    args = ap.parse_args()

    ram = total_ram_bytes()
    ram_cap = ram_capped_max_qubits(ram)
    max_n = min(args.max_qubits, ram_cap)
    print(f"RAM {ram / 2**30:.1f} GiB -> state may use {RAM_FRACTION:.0%} "
          f"= {RAM_FRACTION * ram / 2**30:.1f} GiB -> RAM cap {ram_cap} qubits; "
          f"running {args.min_qubits}..{max_n} "
          f"({BYTES_PER_AMPLITUDE * 2**max_n / 2**30:.2f} GiB at the top)")

    build = qsim._build_info()
    env_threads = os.environ.get("OMP_NUM_THREADS")
    print(f"OpenMP compiled in: {build['openmp']}, threads used: {build['threads']}"
          f" (OMP_NUM_THREADS={env_threads or 'unset'})")
    if env_threads and int(env_threads) != build["threads"]:
        print(f"WARNING: asked for {env_threads} threads but got {build['threads']}")

    print(f"\n{'qubits':>6} {'gates':>6} {'median s':>10} {'ns/amp/gate':>12}")
    rows = []
    for n in range(args.min_qubits, max_n + 1):
        r = time_one_size(n)
        rows.append(r)
        print(f"{n:>6} {r['gates']:>6} {r['median_s']:>10.4f} "
              f"{r['ns_per_amp_gate']:>12.3f}", flush=True)

    out = {
        "label": args.label,
        "date": dt.datetime.now().isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "machine": {
            "cpu": cpu_name(),
            "logical_cpus": os.cpu_count(),
            "ram_gib": round(ram / 2**30, 1),
            "platform": platform.platform(),
            "python": platform.python_version(),
        },
        "openmp": build["openmp"],
        "threads": build["threads"],
        "omp_num_threads_env": env_threads,
        "results": rows,
    }
    path = ROOT / "benchmarks" / "results" / "thread_scaling" / f"{args.label}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nsaved {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
