"""All benchmark plots, drawn from the CSVs alone (so `make plots` needs no rerun).

Colours: the first three slots of a colour-blind-validated categorical palette,
one per engine (own simulator = blue, CUDA-Q CPU = orange, CUDA-Q GPU = aqua).
A variant of an engine (1 thread, fp32) keeps its engine's colour and is dashed.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
CHEMICAL_ACCURACY_MHA = 1.6

SERIES_STYLE = {
    ("own-cpu", "fp64"): dict(color=BLUE, ls="-", marker="o", label="Own simulator, CPU (all threads)"),
    ("own-cpu-1t", "fp64"): dict(color=BLUE, ls="--", marker="o", mfc="white",
                                 label="Own simulator, CPU (1 thread)"),
    ("cudaq-cpu", "fp64"): dict(color=ORANGE, ls="-", marker="s", label="CUDA-Q qpp-cpu"),
    ("cudaq-gpu", "fp64"): dict(color=AQUA, ls="-", marker="D", label="CUDA-Q GPU (nvidia, fp64)"),
    ("cudaq-gpu", "fp32"): dict(color=AQUA, ls="--", marker="D", mfc="white",
                                label="CUDA-Q GPU (nvidia, fp32)"),
}


def _style_axes(ax) -> None:
    ax.grid(True, which="major", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2)


def read_csv(path: Path) -> list[dict]:
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def _num(x: str) -> float | None:
    return float(x) if x not in ("", None) else None


# --------------------------------------------------------------------------- #
# GHZ
# --------------------------------------------------------------------------- #

def ghz_series(rows: list[dict]) -> dict[tuple[str, str], dict[int, tuple[float, float]]]:
    """(backend, precision) -> {n: (median_s, std_s)} for rows with status ok."""
    out: dict[tuple[str, str], dict[int, tuple[float, float]]] = defaultdict(dict)
    for r in rows:
        if r["status"] == "ok":
            out[(r["backend"], r["precision"])][int(r["n"])] = (float(r["median_s"]), float(r["std_s"]))
    return dict(out)


def gpu_speedups(series, gpu_key=("cudaq-gpu", "fp64"),
                 cpu_keys=(("own-cpu", "fp64"), ("cudaq-cpu", "fp64"))) -> dict:
    """cpu_key -> {n: cpu_median / gpu_median} where both ran."""
    gpu = series.get(gpu_key, {})
    return {k: {n: series[k][n][0] / gpu[n][0] for n in sorted(gpu) if n in series.get(k, {})}
            for k in cpu_keys if k in series}


def _skip_summary(rows: list[dict]) -> str:
    """One line per backend saying from which n it was skipped, and why."""
    first: dict[tuple[str, str, str], int] = {}
    for r in rows:
        if r["status"] != "ok":
            key = (r["backend"], r["precision"], r["status"])
            first[key] = min(first.get(key, 99), int(r["n"]))
    parts = []
    for (backend, precision, status), n in sorted(first.items(), key=lambda kv: kv[1]):
        label = SERIES_STYLE.get((backend, precision), {}).get("label", f"{backend} {precision}")
        why = {"skipped_memory": "not enough free memory", "skipped_time_limit": "time limit",
               "error": "error"}.get(status, status)
        parts.append(f"{label}: n ≥ {n} skipped ({why})")
    return "\n".join(parts)


def plot_ghz(csv_path: Path, out_png: Path) -> None:
    rows = read_csv(csv_path)
    series = ghz_series(rows)
    machine = rows[0]["machine"] if rows else "unknown machine"
    fig, (ax_t, ax_s) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.35, 1]})

    for key, pts in series.items():
        st = SERIES_STYLE.get(key, dict(color=INK_2, ls=":", marker="x", label=f"{key[0]} {key[1]}"))
        ns = sorted(pts)
        ax_t.errorbar(ns, [pts[n][0] for n in ns], yerr=[pts[n][1] for n in ns], lw=2, ms=6,
                      capsize=2, **st)
    ax_t.set_yscale("log")
    ax_t.set_xlabel("qubits n", color=INK)
    ax_t.set_ylabel("median time to simulate GHZ(n) statevector (s, log)", color=INK)
    ax_t.set_title("Runtime: lower is better", color=INK, loc="left")
    ax_t.xaxis.get_major_locator().set_params(integer=True)
    ax_t.legend(frameon=False, fontsize=9, loc="upper left")
    _style_axes(ax_t)

    speed = gpu_speedups(series)
    if any(speed.values()):
        for key, color in ((("own-cpu", "fp64"), BLUE), (("cudaq-cpu", "fp64"), ORANGE)):
            pts = speed.get(key, {})
            if not pts:
                continue
            ns = sorted(pts)
            ax_s.plot(ns, [pts[n] for n in ns], color=color, lw=2, marker="o", ms=6,
                      label=f"GPU vs {SERIES_STYLE[key]['label']}")
            ax_s.annotate(f"{pts[ns[-1]]:,.0f}×", (ns[-1], pts[ns[-1]]), xytext=(6, 0),
                          textcoords="offset points", va="center", color=INK, fontsize=9)
        ax_s.axhline(1, color=INK_2, lw=1, ls=":")
        ax_s.set_yscale("log")
        ax_s.set_ylabel("speed-up of CUDA-Q GPU (fp64) (×, log)", color=INK)
        # bottom right, above the 1x line: the end labels sit top right
        ax_s.legend(frameon=False, fontsize=9, loc="lower right", bbox_to_anchor=(1, 0.1))
        ax_s.xaxis.get_major_locator().set_params(integer=True)
    else:
        ax_s.text(0.5, 0.5, "no GPU column\n\nno NVIDIA GPU on this machine;\n"
                  "GPU runs come from\nnotebooks/colab_quickstart.ipynb on a T4",
                  ha="center", va="center", color=INK_2, fontsize=11, transform=ax_s.transAxes)
        ax_s.set_xticks([])
        ax_s.set_yticks([])
    ax_s.set_xlabel("qubits n", color=INK)
    ax_s.set_title("GPU speed-up: higher is better", color=INK, loc="left")
    _style_axes(ax_s)

    fig.suptitle(f"GHZ statevector simulation, complex128 — {machine}", color=INK, fontsize=11.5,
                 x=0.01, ha="left")
    note = _skip_summary(rows)
    if note:
        fig.text(0.01, 0.005, note, color=INK_2, fontsize=8, va="bottom")
    fig.tight_layout(rect=(0, 0.03 + 0.022 * note.count("\n"), 1, 0.96))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# H2
# --------------------------------------------------------------------------- #

def plot_h2_pes(csv_path: Path, out_png: Path, e_dissociation: float | None = None,
                machine: str = "", fci_min: tuple[float, float] | None = None) -> None:
    """Energy curves (top) and |VQE - FCI| with the chemical-accuracy band (bottom)."""
    rows = read_csv(csv_path)
    R = [float(r["R"]) for r in rows]
    col = {k: [_num(r[k]) for r in rows] for k in ("E_own", "E_cudaq", "E_fci", "E_hf",
                                                    "err_own_mha", "err_cudaq_mha")}
    fig, (ax_e, ax_d) = plt.subplots(2, 1, figsize=(8.5, 8), sharex=True,
                                     gridspec_kw={"height_ratios": [1.5, 1]})
    ax_e.plot(R, col["E_hf"], color=INK_2, lw=1.5, ls="--", label="Hartree-Fock (PySCF)")
    ax_e.plot(R, col["E_fci"], color=INK, lw=2, label="FCI, exact (PySCF)")
    ax_e.plot(R, col["E_own"], ls="none", marker="o", ms=7, mfc="none", mec=BLUE, mew=1.6,
              label="VQE, own simulator")
    if any(v is not None for v in col["E_cudaq"]):
        ax_e.plot(R, col["E_cudaq"], ls="none", marker="x", ms=6, color=ORANGE, mew=1.6,
                  label="VQE, CUDA-Q")
    if e_dissociation is not None:
        ax_e.axhline(e_dissociation, color=INK_2, lw=1, ls=":")
        ax_e.annotate(f"2 × E(H atom, UHF/STO-3G) = {e_dissociation:.4f} Ha", (R[-1], e_dissociation),
                      xytext=(0, 5), textcoords="offset points", ha="right", color=INK_2, fontsize=8.5)
    if fci_min is None:  # fall back to the lowest grid point
        i_min = min(range(len(R)), key=lambda i: col["E_fci"][i])
        fci_min = (R[i_min], col["E_fci"][i_min])
    ax_e.annotate(f"FCI minimum {fci_min[1]:.4f} Ha at {fci_min[0]:.3f} Å",
                  fci_min, xytext=(0.85, -0.80), textcoords="data",  # empty space above the well
                  color=INK, fontsize=9, arrowprops=dict(arrowstyle="-", color=INK_2, lw=0.8))
    ax_e.set_ylabel("energy (Hartree)", color=INK)
    ax_e.set_title("H₂ potential energy curve (STO-3G, 4 qubits, UCCSD)", color=INK, loc="left")
    ax_e.legend(frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(1, 0.9))
    _style_axes(ax_e)

    ax_d.axhspan(1e-16, CHEMICAL_ACCURACY_MHA, color=AQUA, alpha=0.12, lw=0)
    ax_d.axhline(CHEMICAL_ACCURACY_MHA, color=AQUA, lw=1.2)
    ax_d.text(R[0], CHEMICAL_ACCURACY_MHA * 1.4, "chemical accuracy 1.6 mHa", color=INK, fontsize=8.5)
    floor = 1e-12  # exact zeros drawn at a visible floor
    for key, st in (("err_own_mha", dict(color=BLUE, marker="o", mfc="none", label="own simulator")),
                    ("err_cudaq_mha", dict(color=ORANGE, marker="x", label="CUDA-Q"))):
        vals = [None if v is None else max(abs(v), floor) for v in col[key]]
        if any(v is not None for v in vals):
            ax_d.plot(R, vals, lw=1, ms=5, **st)
    ax_d.set_yscale("log")
    ax_d.set_ylim(floor / 3, 30)
    ax_d.set_xlabel("H–H bond length R (Å)", color=INK)
    ax_d.set_ylabel("|E_VQE − E_FCI| (mHa, log)", color=INK)
    ax_d.legend(frameon=False, fontsize=9, loc="center right")
    _style_axes(ax_d)
    if machine:
        fig.text(0.01, 0.005, f"run on: {machine}", color=INK_2, fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_h2_convergence(csv_path: Path, out_png: Path, e_fci: float, bond: float,
                        machine: str = "") -> None:
    """Energy error vs optimizer iteration for both simulators at one bond length."""
    rows = read_csv(csv_path)
    fig, (ax_e, ax_d) = plt.subplots(1, 2, figsize=(12, 4.6))
    for backend, color, marker, label in (("own", BLUE, "o", "own simulator"),
                                          ("cudaq", ORANGE, "s", "CUDA-Q")):
        pts = [r for r in rows if r["backend"] == backend]
        if not pts:
            continue
        it = [int(r["iteration"]) for r in pts]
        ax_e.plot(it, [float(r["energy"]) for r in pts], color=color, marker=marker, ms=5, lw=2, label=label)
        ax_d.plot(it, [max(abs(float(r["error_mha"])), 1e-12) for r in pts], color=color,
                  marker=marker, ms=5, lw=2, label=label)
    ax_e.axhline(e_fci, color=INK, lw=1, ls=":")
    ax_e.annotate(f"FCI {e_fci:.6f} Ha", (1, e_fci), xycoords=("axes fraction", "data"),
                  xytext=(-4, 8), textcoords="offset points", ha="right", color=INK, fontsize=9)
    ax_e.set_ylabel("energy (Hartree)", color=INK)
    ax_d.axhspan(1e-13, CHEMICAL_ACCURACY_MHA, color=AQUA, alpha=0.12, lw=0)
    ax_d.axhline(CHEMICAL_ACCURACY_MHA, color=AQUA, lw=1.2)
    ax_d.set_yscale("log")
    ax_d.set_ylabel("|E − E_FCI| (mHa, log)", color=INK)
    for ax, title in ((ax_e, "Energy per BFGS iteration"), (ax_d, "Error vs exact (FCI)")):
        ax.set_xlabel("BFGS iteration (0 = Hartree-Fock start)", color=INK)
        ax.set_title(title, color=INK, loc="left")
        ax.xaxis.get_major_locator().set_params(integer=True)
        ax.legend(frameon=False, fontsize=9)
        _style_axes(ax)
    fig.suptitle(f"H₂ VQE convergence at R = {bond} Å (same BFGS settings for both)",
                 color=INK, x=0.01, ha="left")
    if machine:
        fig.text(0.01, 0.005, f"run on: {machine}", color=INK_2, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
