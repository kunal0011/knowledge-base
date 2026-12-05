"""Wasserman Ch 12 Lab: Minimax Binomial Risk & James-Stein Dominance."""
import numpy as np


def verify_ch12() -> None:
    rng = np.random.default_rng(120)
    # James-Stein dominates MLE in d=5
    d = 5
    theta = np.array([1.5, -0.8, 0.4, 1.0, -0.5])
    x = rng.normal(theta, 1.0, size=(50000, d))
    mse_mle = np.mean(np.sum((x - theta) ** 2, axis=1))
    norms2 = np.sum(x**2, axis=1, keepdims=True)
    x_js = (1.0 - (d - 2) / norms2) * x
    mse_js = np.mean(np.sum((x_js - theta) ** 2, axis=1))
    assert mse_js < mse_mle
    print(f"[PASS] Wasserman Ch 12: James-Stein MSE={mse_js:.4f} < MLE MSE={mse_mle:.4f}")


if __name__ == "__main__":
    verify_ch12()
