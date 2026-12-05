"""Stat 110 Ch 10 Lab: Markov/Chebyshev/Chernoff Bounds & CLT Approximation."""
import math
import numpy as np


def verify_ch10() -> None:
    rng = np.random.default_rng(100)
    # Type 1: Pois(4) >= 8
    x = rng.poisson(4.0, size=200000)
    p_true = np.mean(x >= 8)
    assert p_true <= np.exp(4.0) / 256.0 <= 0.25 <= 0.5

    # Type 2: 100 die rolls sum >= 380
    sums = rng.integers(1, 7, size=(200000, 100)).sum(axis=1)
    p_sim = np.mean(sums >= 380)
    z = (379.5 - 350.0) / math.sqrt(100 * 35.0 / 12.0)
    p_clt = 1.0 - 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    assert np.isclose(p_sim, p_clt, atol=0.005)
    print(f"[PASS] Stat 110 Ch 10: CLT={p_clt:.4f} vs Monte Carlo={p_sim:.4f}")


if __name__ == "__main__":
    verify_ch10()
