"""Compare the C++ simulator against the NumPy oracle on random circuits.

Index arithmetic bugs are silent: a wrong bit position still gives a valid
looking state. Random circuits on 1..6 qubits catch them.
"""

import numpy as np
import pytest

import qsim
import qsim_ref as ref

FIXED_1Q = {
    "h": ref.H,
    "x": ref.X,
    "y": ref.Y,
    "z": ref.Z,
    "s": ref.S,
    "t": ref.T,
}


ROTATIONS = {"rx": ref.rx, "ry": ref.ry, "rz": ref.rz, "phase": ref.phase}


def random_unitary(rng: np.random.Generator) -> np.ndarray:
    a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    q, r = np.linalg.qr(a)
    d = np.diag(r)
    return q * (d / np.abs(d))  # fix phases so q is a proper random unitary


def run_random_circuit(n: int, n_gates: int, seed: int):
    rng = np.random.default_rng(seed)
    sim = qsim.State(n)
    psi = ref.zero_state(n)

    for _ in range(n_gates):
        kinds = ["fixed", "random", "rot"] + (
            ["cx", "cz", "cu", "swap"] if n >= 2 else []
        ) + (["mcu"] if n >= 3 else [])
        kind = rng.choice(kinds)
        if kind == "rot":
            name = rng.choice(list(ROTATIONS))
            q = int(rng.integers(n))
            theta = float(rng.uniform(-2 * np.pi, 2 * np.pi))
            getattr(sim, name)(q, theta)
            psi = ref.apply_1q(psi, n, q, ROTATIONS[name](theta))
        elif kind == "mcu":
            # 2 to n-1 random controls, a random target, and a random unitary
            k = int(rng.integers(2, n))
            picked = [int(v) for v in rng.choice(n, size=k + 1, replace=False)]
            controls, t = picked[:-1], picked[-1]
            u = random_unitary(rng)
            sim.apply_multi_controlled_1q(controls, t, u)
            psi = ref.apply_multi_controlled_1q(psi, n, controls, t, u)
        elif kind == "swap":
            a, b = (int(v) for v in rng.choice(n, size=2, replace=False))
            sim.swap(a, b)
            psi = ref.apply_swap(psi, n, a, b)
        elif kind == "fixed":
            name = rng.choice(list(FIXED_1Q))
            q = int(rng.integers(n))
            getattr(sim, name)(q)
            psi = ref.apply_1q(psi, n, q, FIXED_1Q[name])
        elif kind == "random":
            q = int(rng.integers(n))
            u = random_unitary(rng)
            sim.apply_1q(q, u)
            psi = ref.apply_1q(psi, n, q, u)
        else:
            c, t = (int(v) for v in rng.choice(n, size=2, replace=False))
            if kind == "cx":
                sim.cx(c, t)
                psi = ref.apply_controlled_1q(psi, n, c, t, ref.X)
            elif kind == "cz":
                sim.cz(c, t)
                psi = ref.apply_controlled_1q(psi, n, c, t, ref.Z)
            else:
                u = random_unitary(rng)
                sim.apply_controlled_1q(c, t, u)
                psi = ref.apply_controlled_1q(psi, n, c, t, u)
    return sim, psi


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6])
@pytest.mark.parametrize("seed", range(10))
def test_random_circuit_matches_oracle(n: int, seed: int):
    sim, psi = run_random_circuit(n, n_gates=40, seed=seed)
    np.testing.assert_allclose(sim.amplitudes(), psi, atol=1e-10)


@pytest.mark.parametrize("n", [2, 5])
def test_norm_is_preserved(n: int):
    sim, _ = run_random_circuit(n, n_gates=60, seed=123)
    assert sim.probabilities().sum() == pytest.approx(1.0, abs=1e-10)
