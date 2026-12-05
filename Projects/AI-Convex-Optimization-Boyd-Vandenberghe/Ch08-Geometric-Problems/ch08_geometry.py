"""Boyd Ch 8 Lab: Hyperplane & Probability Simplex Projections."""
import numpy as np


def verify_ch08() -> None:
    # Type 1a: Hyperplane projection
    x0 = np.array([4.0, 5.0])
    a = np.array([1.0, 2.0])
    b = 4.0
    proj = x0 + ((b - a @ x0) / (a @ a)) * a
    assert np.allclose(proj, [2.0, 1.0])

    # Type 1b: Simplex projection
    v = np.array([4.0, 5.0])
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, len(v) + 1)
    rho = ind[u - cssv / ind > 0][-1]
    theta = cssv[rho - 1] / rho
    w = np.maximum(v - theta, 0.0)
    assert np.allclose(w, [0.0, 1.0])
    print("[PASS] Boyd Ch 8: Hyperplane & Simplex Projections verified")


if __name__ == "__main__":
    verify_ch08()
