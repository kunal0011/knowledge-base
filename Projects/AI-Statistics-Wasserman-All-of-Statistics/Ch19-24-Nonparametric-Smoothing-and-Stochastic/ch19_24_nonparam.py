"""Wasserman Ch 19-24 Lab: Gaussian KDE & Nadaraya-Watson Kernel Regression."""
import math
import numpy as np


def verify_ch19_24() -> None:
    # Type 1: KDE at x=2 for {1, 2, 4}, h=1
    pts = np.array([1.0, 2.0, 4.0])
    kde_val = np.mean(np.exp(-0.5 * ((2.0 - pts) ** 2)) / math.sqrt(2.0 * math.pi))
    assert np.isclose(kde_val, 0.23163, atol=1e-4)

    # Type 2: Nadaraya-Watson at x=1
    xs = np.array([0.0, 1.0, 2.0])
    ys = np.array([1.0, 3.0, 7.0])
    w = np.exp(-0.5 * ((1.0 - xs) ** 2))
    r_hat = np.sum(w * ys) / np.sum(w)
    assert np.isclose(r_hat, 3.5481, atol=1e-3)
    print(f"[PASS] Wasserman Ch 19-24: KDE(2)={kde_val:.4f}, NW(1)={r_hat:.4f} verified")


if __name__ == "__main__":
    verify_ch19_24()
