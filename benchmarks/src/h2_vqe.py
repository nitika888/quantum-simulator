"""H2 VQE (STO-3G, Jordan-Wigner, 4 qubits, UCCSD) on the own simulator and CUDA-Q.

Both simulators get the *same* qubit Hamiltonian: the phase 1 code
(`python/h2_vqe.py::build_h2`, PySCF integrals -> OpenFermion -> Jordan-Wigner)
produces one list of (coefficient, Pauli string); CUDA-Q receives it converted
term by term into a `cudaq.SpinOperator`.

Ansatz: Hartree-Fock |0011> then UCCSD for 2 electrons in 4 spin orbitals.
  own:    the phase 1 OpenFermion *singlet* UCCSD, 2 parameters, built from the
          repo's own gates (Pauli exponentials).
  CUDA-Q: `cudaq.kernels.uccsd`, 3 parameters (alpha single, beta single, double).
Both contain the double excitation that makes UCCSD exact for H2 in this basis.

Optimizer: the phase 1 settings for both — scipy BFGS, gtol 1e-6, finite-
difference gradients — through one shared function, `minimize_bfgs`.

    python src/h2_vqe.py             # R = 0.30..2.50 Å step 0.05, writes results/
    python src/h2_vqe.py --quick     # 4 bond lengths, < 1 min
    python src/h2_vqe.py --plot-only
"""

from __future__ import annotations

import argparse
import csv
import functools
import json
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import OptimizeResult, minimize

import hardware
from own_sim import load_phase1_vqe

BENCH_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = BENCH_DIR / "results"

CHEMICAL_ACCURACY_HA = 1.6e-3
EQUILIBRIUM_ANGSTROM = 0.735
N_QUBITS = 4
N_ELECTRONS = 2
EXPECTED_PAULI_TERMS = 15
BFGS_OPTIONS = {"gtol": 1e-6}  # identical to the phase 1 VQE (python/h2_vqe.py::run_vqe)

PauliSum = list[tuple[float, str]]
EnergyFn = Callable[[np.ndarray], float]


def bond_lengths(start: float = 0.30, stop: float = 2.50, step: float = 0.05) -> list[float]:
    """Inclusive grid, rounded so 0.30 + k*0.05 prints as written."""
    count = int(round((stop - start) / step)) + 1
    return [round(start + k * step, 10) for k in range(count)]


# --------------------------------------------------------------------------- #
# Chemistry (PySCF)
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Problem:
    R: float
    hamiltonian: PauliSum
    e_hf: float
    e_fci: float
    e_nuclear: float


def problem(R: float) -> Problem:
    """Jordan-Wigner Hamiltonian, RHF and FCI energies at bond length R (Å)."""
    p = load_phase1_vqe().build_h2(float(R))
    return Problem(float(R), list(p.hamiltonian), p.e_hf, p.e_fci, p.e_nuclear)


@functools.lru_cache(maxsize=None)
def hydrogen_atom_uhf() -> float:
    """UHF/STO-3G energy of one H atom (one electron, doublet): about -0.4666 Ha.

    Twice this is where H2 in STO-3G dissociates to; not -0.5 (the exact
    atom), because a minimal basis cannot represent the 1s orbital exactly.
    """
    from pyscf import gto, scf
    atom = gto.M(atom="H 0 0 0", basis="sto-3g", spin=1, verbose=0)
    return float(scf.UHF(atom).run().e_tot)


def fci_minimum(lo: float = 0.6, hi: float = 0.9) -> tuple[float, float]:
    """Equilibrium bond length and energy of the FCI curve (bounded 1-D search)."""
    from scipy.optimize import minimize_scalar
    res = minimize_scalar(lambda r: problem(r).e_fci, bounds=(lo, hi), method="bounded",
                          options={"xatol": 1e-5})
    return float(res.x), float(res.fun)


def openfermionpyscf_hamiltonian(R: float):
    """The same Hamiltonian built independently by OpenFermion-PySCF (for tests)."""
    from openfermion import MolecularData, get_fermion_operator, jordan_wigner
    from openfermionpyscf import run_pyscf
    mol = MolecularData([("H", (0, 0, 0)), ("H", (0, 0, R))], "sto-3g", 1, 0)
    mol = run_pyscf(mol, run_scf=True, run_fci=True)
    return jordan_wigner(get_fermion_operator(mol.get_molecular_hamiltonian())), mol


# --------------------------------------------------------------------------- #
# Energy functions, one per simulator
# --------------------------------------------------------------------------- #

def own_num_parameters() -> int:
    return len(load_phase1_vqe().uccsd_generators())


def own_energy_fn(hamiltonian: PauliSum) -> EnergyFn:
    """The phase 1 energy: build the UCCSD qsim.Circuit, simulate, sum <P>."""
    vqe = load_phase1_vqe()
    return lambda x: float(vqe.energy(x, hamiltonian))


def cudaq_num_parameters() -> int:
    import cudaq_backend
    return cudaq_backend.uccsd_num_parameters(N_ELECTRONS, N_QUBITS)


def cudaq_energy_fn(hamiltonian: PauliSum, device: str = "cpu", precision: str = "fp64") -> EnergyFn:
    """`cudaq.observe` of the same Hamiltonian on CUDA-Q's UCCSD kernel."""
    import cudaq_backend
    cudaq_backend.set_target(device, precision)
    op = cudaq_backend.spin_operator(hamiltonian)
    kernel = cudaq_backend.uccsd_ansatz
    return lambda x: cudaq_backend.observe(kernel, op, [float(v) for v in x], N_QUBITS, N_ELECTRONS)


def cudaq_term_count(hamiltonian: PauliSum) -> int:
    import cudaq_backend
    return int(cudaq_backend.spin_operator(hamiltonian).term_count)


# --------------------------------------------------------------------------- #
# Optimizer (shared by both simulators)
# --------------------------------------------------------------------------- #

@dataclass
class VQERun:
    energy: float
    params: list[float]
    n_evaluations: int
    n_iterations: int
    converged: bool
    history: list[float] = field(default_factory=list)  # energy at start + after each iteration
    seconds: float = 0.0


def minimize_bfgs(energy_fn: EnergyFn, x0: Sequence[float]) -> VQERun:
    """scipy BFGS with the phase 1 settings, recording the energy per iteration."""
    x0 = np.asarray(x0, dtype=float)
    history = [energy_fn(x0)]

    def record(intermediate_result: OptimizeResult) -> None:
        history.append(float(intermediate_result.fun))

    t0 = time.perf_counter()
    res = minimize(energy_fn, x0=x0, method="BFGS", options=BFGS_OPTIONS, callback=record)
    seconds = time.perf_counter() - t0
    return VQERun(float(res.fun), [float(v) for v in res.x], int(res.nfev), int(res.nit),
                  bool(res.success), history, seconds)


def run_both(hamiltonian: PauliSum, x0_own: Sequence[float] | None = None,
             x0_cudaq: Sequence[float] | None = None, use_cudaq: bool = True,
             cudaq_device: str = "cpu") -> tuple[VQERun, VQERun | None]:
    """One VQE per simulator from the given (or Hartree-Fock = zero) parameters."""
    own = minimize_bfgs(own_energy_fn(hamiltonian),
                        np.zeros(own_num_parameters()) if x0_own is None else x0_own)
    if not use_cudaq:
        return own, None
    cq = minimize_bfgs(cudaq_energy_fn(hamiltonian, cudaq_device),
                       np.zeros(cudaq_num_parameters()) if x0_cudaq is None else x0_cudaq)
    return own, cq


# --------------------------------------------------------------------------- #
# Experiments
# --------------------------------------------------------------------------- #

@dataclass
class PESRow:
    R: float
    E_own: float
    E_cudaq: float | None
    E_fci: float
    E_hf: float
    err_own_mha: float
    err_cudaq_mha: float | None
    n_terms: int
    nfev_own: int
    nfev_cudaq: int | None
    converged_own: bool
    converged_cudaq: bool | None


def sweep(Rs: Sequence[float], use_cudaq: bool, cudaq_device: str = "cpu",
          log: Callable[[str], None] = print) -> list[PESRow]:
    """VQE at each R, each point warm-started from the previous point's optimum."""
    rows: list[PESRow] = []
    x_own = x_cq = None
    for R in Rs:
        p = problem(R)
        own, cq = run_both(p.hamiltonian, x_own, x_cq, use_cudaq, cudaq_device)
        x_own, x_cq = own.params, (cq.params if cq else None)
        row = PESRow(R, own.energy, cq.energy if cq else None, p.e_fci, p.e_hf,
                     (own.energy - p.e_fci) * 1e3,
                     (cq.energy - p.e_fci) * 1e3 if cq else None, len(p.hamiltonian),
                     own.n_evaluations, cq.n_evaluations if cq else None,
                     own.converged, cq.converged if cq else None)
        rows.append(row)
        cq_txt = (f"  CUDA-Q {cq.energy:.8f} ({row.err_cudaq_mha:+.1e} mHa)" if cq else "")
        log(f"  R={R:.3f} Å  terms={row.n_terms}  FCI {p.e_fci:.8f}  "
            f"own {own.energy:.8f} ({row.err_own_mha:+.1e} mHa){cq_txt}")
    return rows


@dataclass
class TimingRow:
    backend: str
    precision: str
    median_ms_per_energy: float
    std_ms: float
    evaluations: int


def time_energy_evaluations(hamiltonian: PauliSum, devices: Sequence[str], repeats: int = 30
                            ) -> list[TimingRow]:
    """Wall time of one energy evaluation per backend (the unit of VQE work)."""
    cases: list[tuple[str, str, EnergyFn, int]] = [
        ("own-cpu", "fp64", own_energy_fn(hamiltonian), own_num_parameters())]
    for d in devices:
        cases.append((f"cudaq-{d}", "fp64", cudaq_energy_fn(hamiltonian, d), cudaq_num_parameters()))
    out = []
    for name, precision, fn, n_params in cases:
        if name.startswith("cudaq"):
            import cudaq_backend
            cudaq_backend.set_target(name.split("-")[1], precision)
        x = np.full(n_params, 0.05)
        fn(x)  # warm-up (CUDA-Q compiles the kernel on first use)
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            fn(x)
            times.append((time.perf_counter() - t0) * 1e3)
        out.append(TimingRow(name, precision, statistics.median(times), statistics.stdev(times), repeats))
    return out


def write_csv(path: Path, rows: Sequence) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(type(rows[0]).__dataclass_fields__)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if v is None else v) for k, v in asdict(r).items()})


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--r-min", type=float, default=0.30)
    p.add_argument("--r-max", type=float, default=2.50)
    p.add_argument("--r-step", type=float, default=0.05)
    p.add_argument("--quick", action="store_true", help="4 bond lengths only (under 1 minute)")
    p.add_argument("--no-cudaq", action="store_true", help="own simulator only")
    p.add_argument("--cudaq-device", choices=("cpu", "gpu"), default="cpu",
                   help="CUDA-Q target for the VQE (H2 is 4 qubits: the GPU does not help)")
    p.add_argument("--no-timing", action="store_true", help="skip the per-evaluation timing table")
    p.add_argument("--out-dir", type=Path, default=None,
                   help="default: results/ (results/quick/ with --quick)")
    p.add_argument("--plot-only", action="store_true")
    args = p.parse_args(argv)
    if args.out_dir is None:
        args.out_dir = RESULTS_DIR / "quick" if args.quick else RESULTS_DIR
    return args


def _plot_all(out: Path, meta: dict) -> None:
    import plots
    plots.plot_h2_pes(out / "h2_pes.csv", out / "h2_pes.png",
                      e_dissociation=meta["e_dissociation_2x_h_uhf"], machine=meta["machine"],
                      fci_min=(meta["fci_minimum"]["R_angstrom"], meta["fci_minimum"]["E_hartree"]))
    plots.plot_h2_convergence(out / "h2_convergence.csv", out / "h2_convergence.png",
                              e_fci=meta["convergence"]["e_fci"], bond=meta["convergence"]["R"],
                              machine=meta["machine"])


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    out: Path = args.out_dir
    if args.plot_only:
        _plot_all(out, json.loads((out / "h2_meta.json").read_text()))
        print(f"wrote {out / 'h2_pes.png'}, {out / 'h2_convergence.png'}")
        return 0

    from ghz_benchmark import cudaq_installed, gpu_available
    use_cudaq = not args.no_cudaq and cudaq_installed()
    if not args.no_cudaq and not use_cudaq:
        print("CUDA-Q is not installed: running the own simulator only.")
    if use_cudaq and args.cudaq_device == "gpu" and not gpu_available():
        print("No NVIDIA GPU: running the CUDA-Q VQE on qpp-cpu instead.")
        args.cudaq_device = "cpu"

    machine = hardware.machine_label()
    eq = problem(EQUILIBRIUM_ANGSTROM)
    n_terms = len(eq.hamiltonian)
    print(f"H2 / STO-3G, Jordan-Wigner, {N_QUBITS} qubits: {n_terms} Pauli terms incl. identity"
          + (f" (CUDA-Q SpinOperator: {cudaq_term_count(eq.hamiltonian)} terms)" if use_cudaq else ""))
    if n_terms != EXPECTED_PAULI_TERMS:
        print(f"WARNING: expected {EXPECTED_PAULI_TERMS} Pauli terms, got {n_terms}")
    print(f"UCCSD parameters: own {own_num_parameters()}"
          + (f", CUDA-Q {cudaq_num_parameters()}" if use_cudaq else ""))

    # 1. Convergence at the equilibrium bond length, both from Hartree-Fock.
    own, cq = run_both(eq.hamiltonian, use_cudaq=use_cudaq, cudaq_device=args.cudaq_device)
    conv_rows = []
    for name, run in (("own", own), ("cudaq", cq)):
        if run is None:
            continue
        for k, e in enumerate(run.history):
            conv_rows.append({"backend": name, "iteration": k, "energy": e,
                              "error_mha": (e - eq.e_fci) * 1e3})
        print(f"  R={EQUILIBRIUM_ANGSTROM} Å  {name:<5} E={run.energy:.10f}  "
              f"E-FCI={(run.energy - eq.e_fci) * 1e3:+.2e} mHa  iterations={run.n_iterations}  "
              f"evaluations={run.n_evaluations}  {run.seconds:.3f} s")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "h2_convergence.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["backend", "iteration", "energy", "error_mha"])
        w.writeheader()
        w.writerows(conv_rows)

    # 2. Bond-length sweep, warm-started.
    Rs = [0.5, EQUILIBRIUM_ANGSTROM, 1.5, 2.5] if args.quick else bond_lengths(args.r_min, args.r_max, args.r_step)
    print(f"Sweeping {len(Rs)} bond lengths from {Rs[0]} to {Rs[-1]} Å (warm-started) ...")
    t0 = time.perf_counter()
    rows = sweep(Rs, use_cudaq, args.cudaq_device)
    sweep_seconds = time.perf_counter() - t0
    write_csv(out / "h2_pes.csv", rows)

    # 3. Reference numbers.
    e_h = hydrogen_atom_uhf()
    r_eq, e_min = fci_minimum()
    timing = []
    if not args.no_timing:
        devices = (["cpu"] + (["gpu"] if gpu_available() else [])) if use_cudaq else []
        timing = time_energy_evaluations(eq.hamiltonian, devices)
        write_csv(out / "h2_timing.csv", timing)
        for t in timing:
            print(f"  one energy evaluation: {t.backend:<10} {t.median_ms_per_energy:8.3f} ms")

    errs_own = [abs(r.err_own_mha) for r in rows]
    errs_cq = [abs(r.err_cudaq_mha) for r in rows if r.err_cudaq_mha is not None]
    meta = {
        "machine": machine,
        "hardware": hardware.describe_machine(),
        "pauli_terms": n_terms,
        "uccsd_parameters": {"own": own_num_parameters(),
                             **({"cudaq": cudaq_num_parameters()} if use_cudaq else {})},
        "optimizer": {"method": "BFGS (scipy)", **BFGS_OPTIONS, "gradient": "finite differences",
                      "start": "Hartree-Fock (zeros) at R=0.735; previous optimum in the sweep"},
        "cudaq_device": args.cudaq_device if use_cudaq else None,
        "convergence": {"R": EQUILIBRIUM_ANGSTROM, "e_fci": eq.e_fci, "e_hf": eq.e_hf,
                        "own": {k: v for k, v in asdict(own).items() if k != "history"},
                        "cudaq": ({k: v for k, v in asdict(cq).items() if k != "history"} if cq else None)},
        "sweep": {"n_points": len(rows), "R_min": Rs[0], "R_max": Rs[-1], "seconds": sweep_seconds,
                  "max_abs_err_own_mha": max(errs_own),
                  "max_abs_err_cudaq_mha": max(errs_cq) if errs_cq else None,
                  "all_within_chemical_accuracy": all(e < 1.6 for e in errs_own + errs_cq)},
        "e_h_atom_uhf": e_h,
        "e_dissociation_2x_h_uhf": 2 * e_h,
        "fci_minimum": {"R_angstrom": r_eq, "E_hartree": e_min},
    }
    if use_cudaq:
        import cudaq_backend
        meta["cudaq_version"] = cudaq_backend.version()
    (out / "h2_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    _plot_all(out, meta)
    print(f"FCI minimum: {e_min:.6f} Ha at {r_eq:.4f} Å; dissociation limit 2 x E(H, UHF) = {2 * e_h:.6f} Ha")
    print(f"Max |VQE - FCI| over the sweep: own {max(errs_own):.2e} mHa"
          + (f", CUDA-Q {max(errs_cq):.2e} mHa" if errs_cq else ""))
    print(f"wrote {out}/h2_pes.csv, h2_convergence.csv, h2_meta.json, h2_pes.png, h2_convergence.png")
    ok = meta["sweep"]["all_within_chemical_accuracy"]
    if not ok:
        print("FAILED: some points are outside chemical accuracy (1.6 mHa)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
