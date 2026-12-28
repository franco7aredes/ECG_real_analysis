"""
Functional-analytic error metrics in L^p spaces and Bounded Variation (BV).

For a uniformly sampled signal on [a, b] with step dt = 1 / fs:
    ||e||_{L^1}   = sum(|e_i|) * dt
    ||e||_{L^2}   = sqrt(sum(e_i^2) * dt)
    ||e||_{L^inf} = max(|e_i|)
"""

from dataclasses import dataclass
import numpy as np

from src.filters.tv_condat import total_variation


@dataclass(frozen=True)
class FunctionalMetrics:
    """
    Summary of L^p reconstruction errors, SNR, and total variation.
    """

    l1_error: float
    l2_error: float
    linf_error: float
    snr_db: float
    tv_estimate: float
    tv_reference: float


def lp_error(reference: np.ndarray, estimate: np.ndarray, p: float, fs: float = 1.0) -> float:
    """
    Compute the discrete L^p norm of (reference - estimate) with step dt = 1/fs.
    """
    diff = np.asarray(reference, dtype=np.float64) - np.asarray(estimate, dtype=np.float64)
    dt = 1.0 / fs
    if np.isinf(p):
        return float(np.max(np.abs(diff)))
    if p == 1:
        return float(np.sum(np.abs(diff)) * dt)
    if p == 2:
        return float(np.sqrt(np.sum(diff**2) * dt))
    return float((np.sum(np.abs(diff) ** p) * dt) ** (1.0 / p))


def snr_db(reference: np.ndarray, estimate: np.ndarray) -> float:
    """
    Compute Signal-to-Noise Ratio (SNR) in decibels.
    """
    ref = np.asarray(reference, dtype=np.float64)
    est = np.asarray(estimate, dtype=np.float64)
    sig_power = float(np.sum(ref**2))
    noise_power = float(np.sum((ref - est) ** 2))
    if noise_power == 0.0:
        return float("inf")
    return 10.0 * np.log10(sig_power / noise_power)


def evaluate_functional(
    reference: np.ndarray,
    estimate: np.ndarray,
    fs: float,
) -> FunctionalMetrics:
    """
    Compute all functional-analytic metrics between a ground-truth and estimated signal.
    """
    return FunctionalMetrics(
        l1_error=lp_error(reference, estimate, p=1, fs=fs),
        l2_error=lp_error(reference, estimate, p=2, fs=fs),
        linf_error=lp_error(reference, estimate, p=np.inf, fs=fs),
        snr_db=snr_db(reference, estimate),
        tv_estimate=total_variation(estimate),
        tv_reference=total_variation(reference),
    )
