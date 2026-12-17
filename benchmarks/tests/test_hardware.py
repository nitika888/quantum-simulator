"""Memory estimator and hardware detection."""

import pytest

import hardware as hw


def test_statevector_bytes_is_two_to_the_n_amplitudes():
    assert hw.statevector_bytes(0) == 16
    assert hw.statevector_bytes(20) == 16 * 2**20          # 16 MiB
    assert hw.statevector_bytes(30) == 16 * 2**30          # 16 GiB
    assert hw.statevector_bytes(30, "fp32") == 8 * 2**30   # complex64 is half


def test_est_mem_gb_uses_decimal_gigabytes():
    assert hw.est_mem_gb(30) == pytest.approx(17.179869184)
    assert hw.est_mem_gb(20) == pytest.approx(0.016777216)


def test_required_bytes_has_one_and_a_half_headroom():
    assert hw.required_bytes(28) == int(1.5 * 16 * 2**28)


@pytest.mark.parametrize("free_gib, n, ok", [(24, 29, True), (23.9, 30, False), (24.0, 30, True)])
def test_fits(free_gib, n, ok):
    assert hw.fits(n, int(free_gib * 2**30)) is ok


def test_unknown_free_memory_never_fits():
    assert hw.fits(1, None) is False


def test_negative_qubits_rejected():
    with pytest.raises(ValueError):
        hw.statevector_bytes(-1)


def test_free_ram_is_detected_and_plausible():
    free = hw.free_ram_bytes()
    assert free is not None and 0 < free <= hw.total_ram_bytes()


def test_describe_machine_reports_what_a_reader_needs():
    info = hw.describe_machine()
    for key in ("machine", "cpu_model", "logical_cpus", "total_ram_gb", "gpus", "git_commit"):
        assert key in info
