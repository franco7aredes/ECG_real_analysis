"""Unit tests and KKT optimality checks for 1D Total Variation Denoising."""

import numpy as np
import pytest

from src.filters.tv_condat import total_variation, tv_denoise_condat


def _assert_kkt_optimality(y: np.ndarray, x: np.ndarray, lam: float, tol: float = 1e-9) -> None:
    """
    Verify Karush-Kuhn-Tucker (KKT) optimality conditions for the 1D ROF problem:
        1. Mean preservation: sum(y - x) == 0
        2. Dual feasibility:  |p_i| <= lam, where p_i = sum_{j=0}^i (y_j - x_j)
        3. Complementary slackness:
           - x_{i+1} > x_i  =>  p_i = -lam
           - x_{i+1} < x_i  =>  p_i = +lam
    """
    residual = y - x
    assert np.isclose(np.sum(residual), 0.0, atol=tol)

    dual = np.cumsum(residual[:-1])
    assert np.all(np.abs(dual) <= lam + tol)

    diff = np.diff(x)
    pos_jumps = diff > tol
    neg_jumps = diff < -tol

    if np.any(pos_jumps):
        assert np.allclose(dual[pos_jumps], -lam, atol=tol)
    if np.any(neg_jumps):
        assert np.allclose(dual[neg_jumps], lam, atol=tol)


def test_total_variation_properties() -> None:
    """Verify basic analytical properties of discrete total variation."""
    const_sig = np.full(100, 3.14)
    assert total_variation(const_sig) == 0.0

    # For a monotone function, TV(f) = |f(b) - f(a)|
    mono_sig = np.linspace(-2.0, 5.0, 50)
    assert np.isclose(total_variation(mono_sig), 7.0)


def test_zero_lambda_returns_identity() -> None:
    """With lambda = 0, the minimizer must equal the input signal."""
    y = np.array([1.0, -3.5, 2.2, 0.0, 4.8])
    x = tv_denoise_condat(y, lam=0.0)
    assert np.allclose(x, y)


def test_large_lambda_returns_mean() -> None:
    """For sufficiently large lambda, the solution collapses to the global mean."""
    y = np.array([1.0, 5.0, -2.0, 4.0, 2.0])
    x = tv_denoise_condat(y, lam=1e6)
    assert np.allclose(x, np.mean(y))
    assert np.isclose(total_variation(x), 0.0)


def test_kkt_optimality_random_signals() -> None:
    """Verify exact KKT optimality across random signals and regularization scales."""
    rng = np.random.default_rng(42)
    for _ in range(30):
        n = int(rng.integers(2, 500))
        y = rng.standard_normal(n) * 5.0
        lam = float(rng.uniform(0.05, 20.0))
        x = tv_denoise_condat(y, lam)
        _assert_kkt_optimality(y, x, lam)


def test_invalid_inputs_raise() -> None:
    """Ensure invalid dimensions or negative lambda raise ValueError."""
    with pytest.raises(ValueError):
        tv_denoise_condat(np.zeros((2, 2)), lam=1.0)
    with pytest.raises(ValueError):
        tv_denoise_condat(np.array([1.0, 2.0]), lam=-0.5)
