"""qsim and Aer must give the same probabilities (full vectors, no sampling)."""

import numpy as np
import pytest

import compare_simulators as cs

SMALL = {"bell": cs.bell(), "ghz_3": cs.ghz(3), "ghz_5": cs.ghz(5), "ghz_8": cs.ghz(8),
         "asymmetric": cs.asymmetric()}


@pytest.mark.parametrize("name", SMALL)
def test_probabilities_match_aer(name):
    qc = cs.to_basis(SMALL[name])
    diff = np.max(np.abs(cs.qsim_probs(qc) - cs.aer_probs(qc)))
    assert diff < cs.THRESHOLD


def test_threaded_ghz_matches_aer():
    # qsim runs its gates on OpenMP threads from 17 qubits; this also checks that
    # importing qsim before Aer avoids the two-OpenMP-runtimes crash on macOS.
    qc = cs.to_basis(cs.ghz(18))
    assert np.max(np.abs(cs.qsim_probs(qc) - cs.aer_probs(qc))) < cs.THRESHOLD


def test_asymmetric_circuit_detects_reversed_qubit_order():
    qc = cs.to_basis(cs.asymmetric())
    p_qsim, p_aer = cs.qsim_probs(qc), cs.aer_probs(qc)
    reversed_index = [int(format(i, "04b")[::-1], 2) for i in range(16)]
    assert np.max(np.abs(p_qsim[reversed_index] - p_aer)) > 0.1


def test_translator_rejects_unknown_gates():
    qc = cs.QuantumCircuit(2)
    qc.swap(0, 1)
    with pytest.raises(ValueError):
        cs.to_qsim(qc)
