"""Stat 110 Ch 8 Lab: Bank-Post Office, Box-Muller & Uniform Order Statistics."""
import numpy as np


def verify_ch08() -> None:
    rng = np.random.default_rng(88)
    # Bank-Post Office: X ~ Gamma(2, 1), Y ~ Gamma(3, 1) => T=X+Y and W=X/(X+Y) independent
    x = rng.gamma(2.0, 1.0, size=100000)
    y = rng.gamma(3.0, 1.0, size=100000)
    t, w = x + y, x / (x + y)
    assert np.isclose(np.mean(w), 2.0 / 5.0, atol=0.01)
    assert np.isclose(np.corrcoef(t, w)[0, 1], 0.0, atol=0.02)

    # Box-Muller
    u1 = rng.uniform(0.0, 1.0, size=100000)
    u2 = rng.uniform(0.0, 1.0, size=100000)
    zx = np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)
    zy = np.sqrt(-2.0 * np.log(u1)) * np.sin(2.0 * np.pi * u2)
    assert np.isclose(np.var(zx), 1.0, atol=0.03)
    assert np.isclose(np.corrcoef(zx, zy)[0, 1], 0.0, atol=0.02)

    # Uniform order stats n=4
    u = np.sort(rng.uniform(0.0, 1.0, size=(100000, 4)), axis=1)
    assert np.isclose(np.mean(u[:, 0]), 0.2, atol=0.01)
    assert np.isclose(np.mean(u[:, 3] > 0.8), 0.5904, atol=0.01)
    print("[PASS] Stat 110 Ch 8: Bank-Post Office, Box-Muller & Order Stats verified")


if __name__ == "__main__":
    verify_ch08()
