"""Stat 110 Ch 11 Lab: Stationary Distribution, Q^n & Gambler's Ruin."""
import numpy as np


def verify_ch11() -> None:
    Q = np.array([[0.6, 0.4], [0.2, 0.8]])
    pi = np.array([1.0 / 3.0, 2.0 / 3.0])
    assert np.allclose(pi @ Q, pi)
    assert np.allclose(np.linalg.matrix_power(Q, 2)[0, 0], 0.44)
    assert np.allclose(np.linalg.matrix_power(Q, 40)[0], pi)

    p_ruin_biased = (1.0 - 1.5**2) / (1.0 - 1.5**10)
    assert np.isclose(p_ruin_biased, 0.022058, atol=1e-4)
    print("[PASS] Stat 110 Ch 11: Markov Chains & Gambler's Ruin verified")


if __name__ == "__main__":
    verify_ch11()
