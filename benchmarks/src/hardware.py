"""Hardware detection and memory accounting for the benchmarks.

Everything here is read at runtime, so the same code runs on an Apple Silicon
Mac (no NVIDIA GPU) and on a Colab T4, and reports which one it ran on.
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

BYTES_PER_AMPLITUDE = {"fp64": 16, "fp32": 8}  # complex128 / complex64
HEADROOM = 1.5  # need this many statevectors' worth of free memory before running

REPO_ROOT = Path(__file__).resolve().parents[2]


def statevector_bytes(n_qubits: int, precision: str = "fp64") -> int:
    """Size of a dense n-qubit statevector: 2^n amplitudes."""
    if n_qubits < 0:
        raise ValueError("n_qubits must be non-negative")
    return (1 << n_qubits) * BYTES_PER_AMPLITUDE[precision]


def est_mem_gb(n_qubits: int, precision: str = "fp64") -> float:
    """Statevector size in GB (10^9 bytes), the `est_mem_gb` CSV column."""
    return statevector_bytes(n_qubits, precision) / 1e9


def required_bytes(n_qubits: int, precision: str = "fp64", headroom: float = HEADROOM) -> int:
    """Free memory demanded before attempting n qubits."""
    return int(headroom * statevector_bytes(n_qubits, precision))


def fits(n_qubits: int, free_bytes: int | None, precision: str = "fp64",
         headroom: float = HEADROOM) -> bool:
    """True if `free_bytes` covers the headroom. Unknown free memory (None) never fits."""
    return free_bytes is not None and free_bytes >= required_bytes(n_qubits, precision, headroom)


def _run(cmd: list[str]) -> str | None:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return None


def total_ram_bytes() -> int:
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


def free_ram_bytes() -> int | None:
    """Memory a new allocation can get without swapping.

    Linux: MemAvailable. macOS: free + inactive + speculative + purgeable pages
    from vm_stat (memory the kernel hands out without paging anything to disk).
    """
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        m = re.search(r"^MemAvailable:\s+(\d+)\s+kB", meminfo.read_text(), re.M)
        return int(m.group(1)) * 1024 if m else None
    if platform.system() == "Darwin":
        out = _run(["vm_stat"])
        if out is None:
            return None
        page = int(re.search(r"page size of (\d+) bytes", out).group(1))
        pages = 0
        for key in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"):
            m = re.search(rf"^{key}:\s+(\d+)\.", out, re.M)
            pages += int(m.group(1)) if m else 0
        return pages * page
    return None


@dataclass(frozen=True)
class GPU:
    index: int
    name: str
    total_bytes: int
    free_bytes: int
    driver: str


def nvidia_gpus() -> list[GPU]:
    """NVIDIA GPUs visible to nvidia-smi (empty on a Mac or a CPU-only machine)."""
    if shutil.which("nvidia-smi") is None:
        return []
    out = _run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free,driver_version",
                "--format=csv,noheader,nounits"])
    gpus = []
    for line in (out or "").strip().splitlines():
        idx, name, total, free, driver = (s.strip() for s in line.split(","))
        gpus.append(GPU(int(idx), name, int(total) << 20, int(free) << 20, driver))
    return gpus


def free_vram_bytes(index: int = 0) -> int | None:
    for g in nvidia_gpus():
        if g.index == index:
            return g.free_bytes
    return None


def cpu_model() -> str:
    if platform.system() == "Darwin":
        out = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
        if out:
            return out.strip()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        m = re.search(r"^model name\s*:\s*(.+)$", cpuinfo.read_text(), re.M)
        if m:
            return m.group(1).strip()
    return platform.processor() or "unknown CPU"


def is_colab() -> bool:
    return "COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ


def machine_label() -> str:
    """Short human label used in plot titles and the CSV `machine` column."""
    gpus = nvidia_gpus()
    ram = f"{total_ram_bytes() / 2**30:.0f} GiB RAM"
    base = f"{cpu_model()} ({os.cpu_count()} logical CPUs, {ram})"
    if gpus:
        base += f" + {gpus[0].name} ({gpus[0].total_bytes / 2**30:.0f} GiB)"
    if is_colab():
        base = "Colab: " + base
    return base


def git_commit() -> str:
    out = _run(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"])
    if out is None:
        return "unknown (not a git checkout)"
    dirty = _run(["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--untracked-files=no"])
    return out.strip() + ("-dirty" if dirty and dirty.strip() else "")


def describe_machine() -> dict:
    """Everything needed to judge a timing honestly, saved next to the results."""
    return {
        "machine": machine_label(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_model": cpu_model(),
        "logical_cpus": os.cpu_count(),
        "total_ram_gb": round(total_ram_bytes() / 1e9, 2),
        "free_ram_gb_at_start": round((free_ram_bytes() or 0) / 1e9, 2),
        "gpus": [asdict(g) for g in nvidia_gpus()],
        "omp_num_threads_env": os.environ.get("OMP_NUM_THREADS"),
        "colab": is_colab(),
        "git_commit": git_commit(),
    }
