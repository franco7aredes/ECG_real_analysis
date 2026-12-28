"""
Exact 1D Total Variation (TV) Denoising via Condat's O(N) Algorithm.

Solves the discrete 1D Rudin-Osher-Fatemi (ROF) variational problem:
    min_{x in R^N}  0.5 * ||x - y||_2^2 + lam * TV(x)

where TV(x) = sum_{i=0}^{N-2} |x[i+1] - x[i]| is the discrete total variation.

Reference:
    L. Condat, "A Direct Algorithm for 1-D Total Variation Denoising,"
    IEEE Signal Processing Letters, vol. 20, no. 11, pp. 1054-1057, Nov. 2013.
"""

import numpy as np


def total_variation(signal: np.ndarray) -> float:
    """
    Compute the discrete total variation V(x) = sum |x[i+1] - x[i]|.
    """
    x = np.asarray(signal, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError("Input signal must be a 1D array.")
    if x.size <= 1:
        return 0.0
    return float(np.sum(np.abs(np.diff(x))))


def tv_denoise_condat(signal: np.ndarray, lam: float) -> np.ndarray:
    """
    Compute the exact minimizer of the 1D ROF functional using Condat's algorithm.

    Parameters
    ----------
    signal : np.ndarray
        1D input signal y of length N.
    lam : float
        Non-negative regularization parameter (lambda >= 0). Larger values
        enforce stronger total variation penalty (piecewise-constant output).

    Returns
    -------
    np.ndarray
        Denoised 1D signal x of the same length as `signal`.
    """
    y = np.asarray(signal, dtype=np.float64)
    if y.ndim != 1:
        raise ValueError("Input signal must be a 1D array.")
    if lam < 0.0:
        raise ValueError("Regularization parameter 'lam' must be non-negative.")

    n = y.size
    if n <= 1 or lam == 0.0:
        return y.copy()

    x = np.empty(n, dtype=np.float64)
    k = 0
    k0 = 0
    k_plus = 0
    k_minus = 0
    u_min = lam
    u_max = -lam
    v_min = y[0] - lam
    v_max = y[0] + lam
    two_lam = 2.0 * lam

    while True:
        if k == n - 1:
            if u_min < 0.0:
                x[k0 : k_minus + 1] = v_min
                k0 = k_minus + 1
                k = k0
                k_plus = k0
                k_minus = k0
                v_min = y[k]
                v_max = y[k] + two_lam
                u_min = lam
                u_max = -lam
            elif u_max > 0.0:
                x[k0 : k_plus + 1] = v_max
                k0 = k_plus + 1
                k = k0
                k_plus = k0
                k_minus = k0
                v_min = y[k] - two_lam
                v_max = y[k]
                u_min = lam
                u_max = -lam
            else:
                x[k0:n] = v_min + u_min / (k - k0 + 1)
                break
        else:
            u_min += y[k + 1] - v_min
            u_max += y[k + 1] - v_max

            if u_min < -lam:
                x[k0 : k_minus + 1] = v_min
                k0 = k_minus + 1
                k = k0
                k_plus = k0
                k_minus = k0
                v_min = y[k]
                v_max = y[k] + two_lam
                u_min = lam
                u_max = -lam
            elif u_max > lam:
                x[k0 : k_plus + 1] = v_max
                k0 = k_plus + 1
                k = k0
                k_plus = k0
                k_minus = k0
                v_min = y[k] - two_lam
                v_max = y[k]
                u_min = lam
                u_max = -lam
            else:
                k += 1
                if u_min >= lam:
                    v_min += (u_min - lam) / (k - k0 + 1)
                    u_min = lam
                    k_minus = k
                if u_max <= -lam:
                    v_max += (u_max + lam) / (k - k0 + 1)
                    u_max = -lam
                    k_plus = k

    return x

