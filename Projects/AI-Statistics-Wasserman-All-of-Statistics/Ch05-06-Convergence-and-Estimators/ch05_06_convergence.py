"""Wasserman Ch 5-6 Lab: Delta Method & Bias-Variance MSE Comparison."""
import numpy as np


def verify_ch05_06() -> None:
    rng = np.random.default_rng(56)
    # Type 1: Delta method for 1 / X_bar on Expo(lam=2.0)
    lam, n = 2.0, 500
    x = rng.exponential(1.0 / lam, size=(20000, n))
    lam_hat = 1.0 / x.mean(axis=1)
    z = np.sqrt(n) * (lam_hat - lam)
    assert np.isclose(np.var(z), lam**2, rtol=0.05)

    # Type 2: MLE variance has lower MSE than unbiased S^2 for Normal(0, 1)
    g = rng.normal(0.0, 1.0, size=(50000, 10))
    s2 = np.var(g, axis=1, ddof=1)
    mle = np.var(g, axis=1, ddof=0)
    mse_s2 = np.mean((s2 - 1.0) ** 2)
    mse_mle = np.mean((mle - 1.0) ** 2)
    assert mse_mle < mse_s2
    print(f"[PASS] Wasserman Ch 5-6: Delta var={np.var(z):.3f} (~4.0), MSE_MLE={mse_mle:.4f} < MSE_S2={mse_s2:.4f}")


if __name__ == "__main__":
    verify_ch05_06()
