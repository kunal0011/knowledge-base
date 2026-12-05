"""Stat 110 Ch 5 Lab: Continuous PDF, Inverse Transform Sampling & Memorylessness."""
import math
import numpy as np


def verify_ch05() -> None:
    rng = np.random.default_rng(55)
    # Type 2: Inverse transform sampling for Expo(lam=0.5)
    u = rng.uniform(0.0, 1.0, size=100000)
    x = -np.log(u) / 0.5
    assert np.isclose(np.mean(x), 2.0, atol=0.05)
    assert np.isclose(np.var(x), 4.0, atol=0.1)

    # Type 3: Normal standardization
    phi = lambda z: 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    assert np.isclose(phi(2.0) - phi(-1.0), 0.81859, atol=1e-4)

    # Type 4: Memorylessness check
    t = rng.exponential(10.0, size=200000)
    cond_prob = np.mean(t[t > 15.0] > 25.0)
    assert np.isclose(cond_prob, np.exp(-1.0), atol=0.01)
    print(f"[PASS] Stat 110 Ch 5: Inverse Transform & Memorylessness ({cond_prob:.4f}) verified")


if __name__ == "__main__":
    verify_ch05()
