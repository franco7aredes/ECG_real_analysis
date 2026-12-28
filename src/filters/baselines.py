"""
Classical baseline filters for ECG denoising and preprocessing:
- Zero-phase high-pass Butterworth for baseline wander removal.
- 1D Tikhonov (L2 / Sobolev H^1) regularization via banded linear solver.
- Zero-phase low-pass Butterworth filter.
"""

import numpy as np
from scipy.linalg import solve_banded
from scipy.signal import butter, filtfilt


def remove_baseline_wander(
    signal: np.ndarray,
    fs: float,
    cutoff_hz: float = 0.5,
    order: int = 3,
) -> np.ndarray:
    """
    Remove low-frequency baseline wander using a zero-phase high-pass Butterworth filter.
    """
    y = np.asarray(signal, dtype=np.float64)
    nyq = 0.5 * fs
    b, a = butter(order, cutoff_hz / nyq, btype="highpass")
    return filtfilt(b, a, y)


def tikhonov_denoise(signal: np.ndarray, alpha: float) -> np.ndarray:
    """
    Exact 1D Tikhonov (L2-gradient) denoising.

    Minimizes:
        0.5 * ||x - y||_2^2 + 0.5 * alpha * ||D x||_2^2

    where D is the first-order finite difference operator.
    Solved in O(N) via the symmetric tridiagonal system (I + alpha * D^T D) x = y.

    Parameters
    ----------
    signal : np.ndarray
        1D input signal y of length N.
    alpha : float
        Non-negative regularization parameter (alpha >= 0).

    Returns
    -------
    np.ndarray
        Smoothed 1D signal x.
    """
    y = np.asarray(signal, dtype=np.float64)
    if y.ndim != 1:
        raise ValueError("Input signal must be a 1D array.")
    if alpha < 0.0:
        raise ValueError("Regularization parameter 'alpha' must be non-negative.")

    n = y.size
    if n <= 1 or alpha == 0.0:
        return y.copy()

    # Banded representation of symmetric tridiagonal matrix A = I + alpha * D^T D
    # Row 0: upper diagonal (shifted right by 1); Row 1: main diagonal; Row 2: lower diagonal
    ab = np.zeros((3, n), dtype=np.float64)
    ab[0, 1:] = -alpha
    ab[1, :] = 1.0 + 2.0 * alpha
    ab[1, 0] = 1.0 + alpha
    ab[1, -1] = 1.0 + alpha
    ab[2, :-1] = -alpha

    return solve_banded((1, 1), ab, y)


def butterworth_lowpass(
    signal: np.ndarray,
    fs: float,
    cutoff_hz: float = 40.0,
    order: int = 4,
) -> np.ndarray:
    """
    Zero-phase low-pass Butterworth filter for high-frequency noise suppression.
    """
    y = np.asarray(signal, dtype=np.float64)
    nyq = 0.5 * fs
    b, a = butter(order, cutoff_hz / nyq, btype="lowpass")
    return filtfilt(b, a, y)

