"""Wasserman Ch 1-4 Lab: Chebyshev vs Hoeffding Sample Size & Empirical Check."""
import math
import numpy as np


def verify_ch01_04() -> None:
    n_cheb = math.ceil(1.0 / (4 * 0.02 * (0.05**2)))
    n_hoeff = math.ceil(math.log(2.0 / 0.02) / (2.0 * (0.05**2)))
    assert n_cheb == 5000
    assert n_hoeff == 922

    rng = np.random.default_rng(104)
    flips = rng.binomial(n_hoeff, 0.5, size=100000) / n_hoeff
    emp_prob = np.mean(np.abs(flips - 0.5) >= 0.05)
    assert emp_prob <= 0.02
    print(f"[PASS] Wasserman Ch 1-4: n_cheb={n_cheb}, n_hoeff={n_hoeff}, empirical tail={emp_prob:.4f}")


if __name__ == "__main__":
    verify_ch01_04()
