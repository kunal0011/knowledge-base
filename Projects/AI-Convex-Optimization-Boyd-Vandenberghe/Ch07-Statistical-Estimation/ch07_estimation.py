"""Boyd Ch 7 Lab: Logistic Regression Newton Step & MaxEnt."""
import numpy as np


def verify_ch07() -> None:
    x = np.array([-1.0, 2.0])
    y = np.array([0.0, 1.0])
    p0 = 1.0 / (1.0 + np.exp(-0.0 * x))
    g0 = np.sum((p0 - y) * x)
    h0 = np.sum(p0 * (1.0 - p0) * (x**2))
    assert np.isclose(g0, -1.5) and np.isclose(h0, 1.25)

    # Regularized Newton (separable data needs L2 reg for finite w*)
    w = 0.0
    lam = 0.05
    for _ in range(15):
        p = 1.0 / (1.0 + np.exp(-w * x))
        g = np.sum((p - y) * x) + lam * w
        h = np.sum(p * (1.0 - p) * (x**2)) + lam
        w -= g / h
    assert abs(g) < 1e-10
    print(f"[PASS] Boyd Ch 7: Logistic Regression Newton converged to w*={w:.4f}")


if __name__ == "__main__":
    verify_ch07()
