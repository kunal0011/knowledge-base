"""Stat 110 Ch 6 Lab: MGF Moment Extraction & Sum of Independent Normals."""
import numpy as np


def verify_ch06() -> None:
    rng = np.random.default_rng(66)
    x = rng.normal(2.0, 3.0, size=100000)
    y = rng.normal(-1.0, 4.0, size=100000)
    w = 2.0 * x - y + 5.0
    assert np.isclose(np.mean(w), 10.0, atol=0.1)
    assert np.isclose(np.var(w), 52.0, atol=0.5)

    # Expo(2) moments: E[X]=0.5, E[X^2]=0.5
    e = rng.exponential(0.5, size=200000)
    assert np.isclose(np.mean(e), 0.5, atol=0.01)
    assert np.isclose(np.mean(e**2), 0.5, atol=0.02)
    print("[PASS] Stat 110 Ch 6: MGF moments & Normal combination verified")


if __name__ == "__main__":
    verify_ch06()
