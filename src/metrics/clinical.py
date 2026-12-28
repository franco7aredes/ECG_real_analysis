"""
Clinical morphology metrics for ECG denoising evaluation.

Focuses on R-peak amplitude preservation, as excessive smoothing (typical of L2
regularization) attenuates QRS complexes and can distort clinical interpretation.
"""

from dataclasses import dataclass
import numpy as np
from scipy.signal import find_peaks


@dataclass(frozen=True)
class ClinicalMetrics:
    """Summary of QRS / R-peak preservation metrics."""

    n_peaks: int
    r_peak_retention_pct: float
    r_peak_mae_mv: float


def detect_r_peaks(clean_signal: np.ndarray, fs: float) -> np.ndarray:
    """
    Detect R-peak indices on a baseline-corrected clean ECG signal.

    Uses physiological refractory period (~300 ms) and prominence thresholding.
    """
    sig = np.asarray(clean_signal, dtype=np.float64)
    min_distance = int(0.3 * fs)
    prominence = max(0.5 * float(np.std(sig)), 0.2)
    peaks, _ = find_peaks(sig, distance=min_distance, prominence=prominence)
    return peaks


def evaluate_clinical(
    clean_reference: np.ndarray,
    estimate: np.ndarray,
    fs: float,
) -> ClinicalMetrics:
    """
    Measure how well `estimate` preserves the R-peak amplitudes of `clean_reference`.
    """
    ref = np.asarray(clean_reference, dtype=np.float64)
    est = np.asarray(estimate, dtype=np.float64)

    peaks = detect_r_peaks(ref, fs=fs)
    if peaks.size == 0:
        return ClinicalMetrics(n_peaks=0, r_peak_retention_pct=float("nan"), r_peak_mae_mv=float("nan"))

    ref_amps = ref[peaks]
    est_amps = est[peaks]

    # Guard against near-zero reference peaks
    valid = np.abs(ref_amps) > 1e-6
    retention = float(np.mean(est_amps[valid] / ref_amps[valid]) * 100.0) if np.any(valid) else float("nan")
    mae = float(np.mean(np.abs(ref_amps - est_amps)))

    return ClinicalMetrics(
        n_peaks=int(peaks.size),
        r_peak_retention_pct=retention,
        r_peak_mae_mv=mae,
    )

