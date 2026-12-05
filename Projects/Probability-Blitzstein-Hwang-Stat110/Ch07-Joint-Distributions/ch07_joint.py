"""Stat 110 Ch 7 Lab: Joint PDFs, Indicator Covariance & Multinomial Variance."""
import numpy as np


def verify_ch07() -> None:
    rng = np.random.default_rng(77)
    # Type 2: X = I1 + I2, Y = I2 + I3
    flips = rng.integers(0, 2, size=(100000, 3))
    X = flips[:, 0] + flips[:, 1]
    Y = flips[:, 1] + flips[:, 2]
    assert np.isclose(np.cov(X, Y)[0, 1], 0.25, atol=0.01)
    assert np.isclose(np.corrcoef(X, Y)[0, 1], 0.5, atol=0.01)

    # Type 3: Multinomial Var(X1 - X2) = 20
    rolls = rng.multinomial(60, [1/6] * 6, size=100000)
    assert np.isclose(np.var(rolls[:, 0] - rolls[:, 1]), 20.0, atol=0.3)
    print("[PASS] Stat 110 Ch 7: Joint Distributions, Covariance & Multinomial verified")


if __name__ == "__main__":
    verify_ch07()
