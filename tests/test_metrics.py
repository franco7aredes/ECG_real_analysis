"""
Unit tests for functional-analytic (L^p, SNR) and clinical (R-peak) metrics.
"""

import numpy as np

from src.metrics.clinical import detect_r_peaks, evaluate_clinical
from src.metrics.functional import evaluate_functional, lp_error, snr_db


def test_lp_error_analytical_values() -> None:
    """
    Verify L1, L2, and L_inf norms on a constant unit error signal.
    """
    fs = 100.0
    n = 100  # duration = 1.0 second
    ref = np.zeros(n)
    est = np.ones(n) * 2.0

    # Constant error |e(t)| = 2 on [0, 1] => L1 = 2, L2 = 2, L_inf = 2
    assert np.isclose(lp_error(ref, est, p=1, fs=fs), 2.0)
    assert np.isclose(lp_error(ref, est, p=2, fs=fs), 2.0)
    assert np.isclose(lp_error(ref, est, p=np.inf, fs=fs), 2.0)


def test_snr_identical_signals_is_inf() -> None:
    """
    Identical signals must yield infinite SNR and zero errors.
    """
    sig = np.sin(np.linspace(0.0, 2.0 * np.pi, 200))
    metrics = evaluate_functional(sig, sig, fs=200.0)
    assert np.isinf(metrics.snr_db)
    assert metrics.l1_error == 0.0
    assert metrics.l2_error == 0.0
    assert metrics.linf_error == 0.0


def test_clinical_r_peak_retention_synthetic() -> None:
    """
    Verify R-peak detection and amplitude retention on a synthetic pulse train.
    """
    fs = 360.0
    n = int(3.0 * fs)
    clean = np.zeros(n)
    peak_indices = [180, 540, 900]  # 1 Hz heart rate (60 bpm)
    for idx in peak_indices:
        clean[idx] = 2.0

    detected = detect_r_peaks(clean, fs=fs)
    assert np.array_equal(detected, np.array(peak_indices))

    # Attenuated estimate at 80% of original R-peak amplitude
    attenuated = 0.8 * clean
    clin = evaluate_clinical(clean, attenuated, fs=fs)
    assert clin.n_peaks == 3
    assert np.isclose(clin.r_peak_retention_pct, 80.0)
    assert np.isclose(clin.r_peak_mae_mv, 0.4)

