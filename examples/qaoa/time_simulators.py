"""Time GHZ statevector simulation on my simulator (qsim) and on Qiskit Aer.

Times only the simulation: from running the prepared circuit on |0...0> to
having the final statevector as a NumPy array. Circuit construction happens
before the timer starts. 1 warm-up run, then the median of REPEATS runs.

Each simulator is timed in its own subprocess. qsim links Homebrew's libomp and
Aer ships its own; in one process Aer would share qsim's OpenMP runtime, which
made Aer about 2x slower at 16-18 qubits on the Mac this was written on.

Run:  python time_simulators.py        (OMP_NUM_THREADS=6 python ... to limit threads)
Writes results/timing.csv and results/timing.png.
"""

import csv
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
SIZES = list(range(4, 21))
REPEATS = 7


def median_time(run):
    run()  # warm-up
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        run()
        times.append(time.perf_counter() - start)
    return float(np.median(times))


def time_qsim():
    sys.path.insert(0, str(HERE.parents[1] / "python"))  # <repo>/python
    import qsim

    out = {"threads": qsim._build_info()["threads"], "times": []}
    for n in SIZES:
        c = qsim.Circuit(n).h(0)
        for i in range(n - 1):
            c.cx(i, i + 1)
        out["times"].append(median_time(lambda: c.simulate().amplitudes()))
    return out


def time_aer():
    from qiskit import QuantumCircuit
    from qiskit_aer import AerSimulator

    aer = AerSimulator(method="statevector")
    out = {"parallel_threshold": aer.options.statevector_parallel_threshold, "times": []}
    for n in SIZES:
        qc = QuantumCircuit(n)
        qc.h(0)
        for i in range(n - 1):
            qc.cx(i, i + 1)
        qc.save_statevector()
        out["times"].append(
            median_time(lambda: np.asarray(aer.run(qc).result().get_statevector())))
        out["threads"] = aer.run(qc).result().results[0].metadata["parallel_state_update"]
    return out


def cpu_name():
    if sys.platform == "darwin":
        out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                             capture_output=True, text=True)
        return out.stdout.strip()
    if os.path.exists("/proc/cpuinfo"):
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def run_worker(name):
    out = subprocess.run([sys.executable, __file__, name],
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def main():
    q, a = run_worker("qsim"), run_worker("aer")
    print(f"Machine: {cpu_name()}, {os.cpu_count()} logical CPUs, {platform.system()}")
    print(f"qsim: {q['threads']} OpenMP threads (OMP_NUM_THREADS="
          f"{os.environ.get('OMP_NUM_THREADS', 'unset')}); its gates use them from 17 qubits")
    print(f"Aer:  {a['threads']} threads; parallel from {a['parallel_threshold']} qubits")

    rows = []
    for n, tq, ta in zip(SIZES, q["times"], a["times"]):
        rows.append({"n_qubits": n, "qsim_s": f"{tq:.6e}", "aer_s": f"{ta:.6e}",
                     "aer_over_qsim": f"{ta / tq:.2f}"})
        print(f"{n:>3} qubits  qsim {tq * 1e3:8.3f} ms  Aer {ta * 1e3:8.3f} ms  "
              f"Aer/qsim {ta / tq:5.2f}x  {'qsim' if tq < ta else 'Aer'} faster")

    with open(RESULTS / "timing.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(8, 5))
    plt.plot(SIZES, q["times"], "o-", color="hotpink", label=f"qsim ({q['threads']} threads)")
    plt.plot(SIZES, a["times"], "s-", color="gray", label=f"Qiskit Aer ({a['threads']} threads)")
    plt.yscale("log")
    plt.xlabel("qubits (GHZ circuit)")
    plt.ylabel(f"median time of {REPEATS} runs (s)")
    plt.title(f"GHZ statevector simulation, {cpu_name()}")
    plt.legend()
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS / "timing.png", dpi=150)
    print("Wrote", RESULTS / "timing.csv", "and timing.png")


if __name__ == "__main__":
    if len(sys.argv) > 1:  # worker mode: time one simulator, print JSON
        print(json.dumps(time_qsim() if sys.argv[1] == "qsim" else time_aer()))
    else:
        main()
