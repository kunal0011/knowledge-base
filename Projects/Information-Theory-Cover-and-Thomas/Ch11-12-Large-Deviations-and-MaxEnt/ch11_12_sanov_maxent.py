"""Cover & Thomas Ch 11-12 Lab: Sanov's Theorem & Boltzmann MaxEnt."""
import math
import numpy as np


def verify_ch11_12() -> None:
    # Type 1: Sanov exponent for P(Bin(100, 0.5) >= 70)
    kl = 0.7 * math.log2(0.7 / 0.5) + 0.3 * math.log2(0.3 / 0.5)
    p_exact = sum(math.comb(100, k) * (0.5**100) for k in range(70, 101))
    assert p_exact <= 2.0 ** (-100 * kl)

    # Type 2: Boltzmann MaxEnt on energies [0, 1, 2] with E[E]=0.5
    r = (-1.0 + math.sqrt(13.0)) / 6.0
    p_star = np.array([1.0, r, r**2]) / (1.0 + r + r**2)
    assert np.isclose(p_star @ np.array([0.0, 1.0, 2.0]), 0.5)
    print(f"[PASS] Cover Ch 11-12: Sanov bound={2**(-100*kl):.2e} >= exact={p_exact:.2e}, MaxEnt E[E]=0.5")


if __name__ == "__main__":
    verify_ch11_12()
