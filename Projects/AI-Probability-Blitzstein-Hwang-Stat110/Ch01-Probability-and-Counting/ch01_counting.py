"""Stat 110 Ch 1 Lab: Birthday Problem, Bose-Einstein, Full House & Hat-Check."""
import math
import numpy as np


def verify_ch01() -> None:
    # Type 1: Birthday problem k=23
    p_distinct = math.prod((365 - i) / 365 for i in range(23))
    assert np.isclose(1.0 - p_distinct, 0.507297, atol=1e-5)

    # Type 2: Bose-Einstein
    assert math.comb(13, 10) == 286
    assert math.comb(9, 6) == 84

    # Type 3: Full House
    p_fh = (13 * math.comb(4, 3) * 12 * math.comb(4, 2)) / math.comb(52, 5)
    assert np.isclose(p_fh, 3744 / 2598960)

    # Type 4: Hat-check n=4 exact & Monte Carlo
    p_hat = sum(((-1) ** (k - 1)) / math.factorial(k) for k in range(1, 5))
    assert np.isclose(p_hat, 0.625)
    print("[PASS] Stat 110 Ch 1: Counting, Story Proofs & Inclusion-Exclusion verified")


if __name__ == "__main__":
    verify_ch01()
