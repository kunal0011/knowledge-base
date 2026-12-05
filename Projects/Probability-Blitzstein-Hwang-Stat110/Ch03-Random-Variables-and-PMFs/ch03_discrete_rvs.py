"""Stat 110 Ch 3 Lab: PMF, Binomial, Hypergeometric & RV Transformations."""
import math
import numpy as np


def verify_ch03() -> None:
    # Type 2: Bin vs HGeom
    p_bin = math.comb(3, 2) * (0.6**2) * (0.4**1)
    p_hgeom = (math.comb(6, 2) * math.comb(4, 1)) / math.comb(10, 3)
    assert np.isclose(p_bin, 0.432)
    assert np.isclose(p_hgeom, 0.5)

    # Type 3: Y = (X - 1)^2 for X ~ Bin(3, 0.5)
    pmf_x = {k: math.comb(3, k) * 0.5**3 for k in range(4)}
    pmf_y: dict[int, float] = {}
    for x, p in pmf_x.items():
        y = (x - 1) ** 2
        pmf_y[y] = pmf_y.get(y, 0.0) + p
    assert np.isclose(pmf_y[0], 3/8)
    assert np.isclose(pmf_y[1], 4/8)
    assert np.isclose(pmf_y[4], 1/8)
    print("[PASS] Stat 110 Ch 3: Discrete RVs, Binomial & Hypergeometric verified")


if __name__ == "__main__":
    verify_ch03()
