"""Headline numbers for the README, computed from the result CSVs only.

    python src/summarize.py results          # Colab (headline) results
    python src/summarize.py results/mac      # Mac results

Prints nothing it cannot read from a file; anything missing is "pending".
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from plots import ghz_series, gpu_speedups, read_csv

PENDING = "pending (run notebooks/colab_quickstart.ipynb on a T4)"


def ghz_summary(out: Path) -> dict:
    path = out / "ghz_benchmark.csv"
    if not path.exists():
        return {"available": False}
    rows = read_csv(path)
    series = ghz_series(rows)
    largest = {f"{b}/{p}": max(pts) for (b, p), pts in series.items()}
    speed = gpu_speedups(series)
    at_largest = {}
    for (b, p), pts in speed.items():
        if pts:
            n = max(pts)
            at_largest[f"{b}/{p}"] = {"n": n, "speedup": pts[n]}
    common = sorted(set.intersection(*(set(v) for v in series.values()))) if series else []
    return {"available": True, "machine": rows[0]["machine"], "max_qubits": largest,
            "gpu_speedup_at_largest_n": at_largest,
            "median_s_at_largest_common_n": ({k: v[common[-1]][0] for k, v in
                                              ((f"{b}/{p}", pts) for (b, p), pts in series.items())}
                                             | {"n": common[-1]}) if common else None}


def h2_summary(out: Path) -> dict:
    meta_path = out / "h2_meta.json"
    if not meta_path.exists():
        return {"available": False}
    meta = json.loads(meta_path.read_text())
    timing_path = out / "h2_timing.csv"
    timing = ({r["backend"]: float(r["median_ms_per_energy"]) for r in read_csv(timing_path)}
              if timing_path.exists() else {})
    return {"available": True, "machine": meta["machine"], **meta["sweep"],
            "pauli_terms": meta["pauli_terms"], "uccsd_parameters": meta["uccsd_parameters"],
            "fci_minimum": meta["fci_minimum"], "dissociation": meta["e_dissociation_2x_h_uhf"],
            "ms_per_energy_evaluation": timing}


def main(argv: list[str]) -> int:
    out = Path(argv[1]) if len(argv) > 1 else Path(__file__).resolve().parents[1] / "results"
    ghz, h2 = ghz_summary(out), h2_summary(out)
    print(f"== {out}")
    if ghz["available"]:
        print(f"GHZ machine: {ghz['machine']}")
        for k, n in ghz["max_qubits"].items():
            print(f"  largest n run   {k:<18} {n}")
        if ghz["gpu_speedup_at_largest_n"]:
            for k, v in ghz["gpu_speedup_at_largest_n"].items():
                print(f"  GPU speed-up vs {k:<18} {v['speedup']:,.1f}x at n={v['n']}")
        else:
            print(f"  GPU speed-up: {PENDING}")
        if ghz["median_s_at_largest_common_n"]:
            m = dict(ghz["median_s_at_largest_common_n"])
            n = m.pop("n")
            print(f"  median seconds at n={n} (largest n every column ran): "
                  + ", ".join(f"{k} {v:.4g}" for k, v in m.items()))
    else:
        print(f"GHZ: {PENDING}")
    if h2["available"]:
        print(f"H2 machine: {h2['machine']}")
        print(f"  {h2['n_points']} bond lengths {h2['R_min']}-{h2['R_max']} Å, {h2['pauli_terms']} Pauli terms, "
              f"UCCSD params {h2['uccsd_parameters']}")
        print(f"  max |VQE - FCI|: own {h2['max_abs_err_own_mha']:.2e} mHa, "
              f"CUDA-Q {h2['max_abs_err_cudaq_mha']:.2e} mHa "
              f"(all within 1.6 mHa: {h2['all_within_chemical_accuracy']})")
        print(f"  FCI minimum {h2['fci_minimum']['E_hartree']:.6f} Ha at {h2['fci_minimum']['R_angstrom']:.4f} Å; "
              f"dissociation 2 x E(H) = {h2['dissociation']:.6f} Ha")
        for k, v in h2["ms_per_energy_evaluation"].items():
            print(f"  one energy evaluation {k:<10} {v:.3f} ms")
    else:
        print("H2: not run in this folder")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
