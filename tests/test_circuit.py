"""Circuit object: build once, run many times, round-trip through JSON."""

import json

import numpy as np
import pytest

import qsim
from test_random_circuits import random_unitary


def test_ghz_circuit():
    c = qsim.Circuit(3).h(0).cx(0, 1).cx(1, 2)
    assert len(c) == 3
    amps = c.simulate().amplitudes()
    expected = np.zeros(8, dtype=complex)
    expected[0] = expected[7] = 1 / np.sqrt(2)
    np.testing.assert_allclose(amps, expected, atol=1e-12)


def build_random(n, n_gates, seed):
    """Apply the same random gates to a Circuit and, directly, to a State."""
    rng = np.random.default_rng(seed)
    circ = qsim.Circuit(n)
    direct = qsim.State(n)
    one = ["h", "x", "y", "z", "s", "t"]
    rot = ["rx", "ry", "rz", "phase"]
    kinds = ["one", "rot", "u"] + (["two", "cu"] if n >= 2 else []) + (["multi"] if n >= 3 else [])
    for _ in range(n_gates):
        kind = rng.choice(kinds)
        if kind == "one":
            g, q = rng.choice(one), int(rng.integers(n))
            getattr(circ, g)(q)
            getattr(direct, g)(q)
        elif kind == "rot":
            g, q, th = rng.choice(rot), int(rng.integers(n)), float(rng.uniform(-np.pi, np.pi))
            getattr(circ, g)(q, th)
            getattr(direct, g)(q, th)
        elif kind == "u":
            q, m = int(rng.integers(n)), random_unitary(rng)
            circ.u([], q, m)
            direct.apply_1q(q, m)
        elif kind == "two":
            g = rng.choice(["swap", "cx", "cz"])
            a, b = (int(v) for v in rng.choice(n, size=2, replace=False))
            getattr(circ, g)(a, b)
            getattr(direct, g)(a, b)
        elif kind == "cu":
            a, b = (int(v) for v in rng.choice(n, size=2, replace=False))
            m = random_unitary(rng)
            circ.u([a], b, m)
            direct.apply_controlled_1q(a, b, m)
        else:
            g = rng.choice(["mcx", "mcz"])
            picked = [int(v) for v in rng.choice(n, size=int(rng.integers(3, n + 1)), replace=False)]
            getattr(circ, g)(picked[:-1], picked[-1])
            getattr(direct, g)(picked[:-1], picked[-1])
    return circ, direct


@pytest.mark.parametrize("n", [1, 2, 3, 5])
@pytest.mark.parametrize("seed", range(5))
def test_circuit_matches_direct_calls_exactly(n, seed):
    circ, direct = build_random(n, 40, seed)
    # Same kernels in the same order, so the result is bit-for-bit identical.
    np.testing.assert_array_equal(circ.simulate().amplitudes(), direct.amplitudes())


def test_circuit_can_be_rerun():
    circ, _ = build_random(4, 30, seed=1)
    a, b = circ.simulate(), circ.simulate()
    np.testing.assert_array_equal(a.amplitudes(), b.amplitudes())
    assert len(circ) == 30


@pytest.mark.parametrize("seed", range(3))
def test_json_round_trip(seed):
    circ, _ = build_random(4, 30, seed)
    text = json.dumps(circ.to_ops())
    back = qsim.Circuit.from_ops(4, json.loads(text))
    assert back.to_ops() == json.loads(text)
    np.testing.assert_array_equal(back.simulate().amplitudes(), circ.simulate().amplitudes())


def test_op_dict_format():
    c = qsim.Circuit(3).rz(2, 0.5).ccx(0, 1, 2)
    assert c.to_ops() == [
        {"gate": "rz", "qubits": [2], "params": [0.5]},
        {"gate": "mcx", "qubits": [0, 1, 2], "params": []},
    ]


def test_run_needs_matching_qubit_count():
    with pytest.raises(ValueError):
        qsim.Circuit(2).h(0).run(qsim.State(3))


def test_unknown_gate_name_raises():
    with pytest.raises(ValueError):
        qsim.Circuit(2).append({"gate": "foo", "qubits": [0]})


# --- validate(): ops are rejected when appended, not later at run time ------

@pytest.mark.parametrize(
    "op",
    [
        {"gate": "h", "qubits": [2]},                       # qubit out of range
        {"gate": "h", "qubits": [-1]},                      # negative qubit
        {"gate": "h", "qubits": [0, 1]},                    # too many qubits
        {"gate": "h", "qubits": [0], "params": [0.3]},      # unexpected angle
        {"gate": "rx", "qubits": [0]},                      # missing angle
        {"gate": "rx", "qubits": [0], "params": [1, 2]},    # too many angles
        {"gate": "cx", "qubits": [0]},                      # needs 2 qubits
        {"gate": "cx", "qubits": [1, 1]},                   # repeated qubit
        {"gate": "swap", "qubits": [0, 1, 0]},              # too many qubits
        {"gate": "mcx", "qubits": []},                      # no target
        {"gate": "mcz", "qubits": [0, 0]},                  # repeated qubit
    ],
)
def test_invalid_ops_are_rejected_on_append(op):
    c = qsim.Circuit(2)
    with pytest.raises(ValueError):
        c.append(op)
    assert len(c) == 0  # nothing was added


def test_builder_methods_are_validated_too():
    c = qsim.Circuit(2).h(0)
    with pytest.raises(ValueError):
        c.cx(0, 0)
    with pytest.raises(ValueError):
        c.u([1], 1, np.eye(2))
    assert len(c) == 1


def test_valid_edge_cases_are_accepted():
    c = qsim.Circuit(2)
    c.append({"gate": "mcx", "qubits": [1]})  # no controls: plain X
    c.u([], 0, np.eye(2))
    assert len(c) == 2
