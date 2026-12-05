"""Stat 110 Ch 13 Lab: Poisson Process Superposition, Thinning & Chicken-Egg."""
import numpy as np


def verify_ch13() -> None:
    rng = np.random.default_rng(13)
    # Type 1: Competing exponentials
    tb = rng.exponential(1.0 / 3.0, size=100000)
    tt = rng.exponential(1.0 / 5.0, size=100000)
    assert np.isclose(np.mean(np.minimum(tb, tt)), 1.0 / 8.0, atol=0.005)
    assert np.isclose(np.mean(tb < tt), 3.0 / 8.0, atol=0.01)

    # Type 2: Chicken-Egg independence
    n = rng.poisson(10.0, size=100000)
    spam = rng.binomial(n, 0.2)
    ham = n - spam
    assert np.isclose(np.cov(spam, ham)[0, 1], 0.0, atol=0.05)
    print("[PASS] Stat 110 Ch 13: Poisson Processes & Chicken-Egg verified")


if __name__ == "__main__":
    verify_ch13()
