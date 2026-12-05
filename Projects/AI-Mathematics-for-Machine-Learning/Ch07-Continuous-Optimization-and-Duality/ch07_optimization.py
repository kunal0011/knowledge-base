"""Chapter 7 Lab: GD vs Momentum on Ill-Conditioned Quadratic, KKT & Water-Filling."""
import numpy as np


def verify_gd_vs_momentum() -> None:
    A = np.diag([1.0, 100.0])
    # GD with gamma = 0.015 (< 2/100)
    x_gd = np.array([10.0, 10.0])
    for _ in range(150):
        x_gd = x_gd - 0.015 * (A @ x_gd)

    # Heavy-ball momentum
    x_mom = np.array([10.0, 10.0])
    v = np.zeros(2)
    for _ in range(150):
        v = 0.85 * v - 0.015 * (A @ x_mom)
        x_mom = x_mom + v

    f_gd = 0.5 * x_gd @ A @ x_gd
    f_mom = 0.5 * x_mom @ A @ x_mom
    assert f_mom < f_gd
    print(f"[PASS] 150 steps: GD loss={f_gd:.4f}, Momentum loss={f_mom:.4e}")


def verify_kkt_quadratic() -> None:
    # min x1^2 + x2^2 s.t. x1 + 2*x2 >= 5 => x* = (1, 2), f* = 5, lambda* = 2
    x_star = np.array([1.0, 2.0])
    lam = 2.0
    grad_L = 2.0 * x_star - lam * np.array([1.0, 2.0])
    assert np.allclose(grad_L, 0.0)
    assert np.isclose(x_star[0] + 2.0 * x_star[1], 5.0)
    print("[PASS] KKT stationarity and complementary slackness verified at x*=(1, 2)")


def verify_water_filling() -> None:
    alpha = np.array([0.2, 0.5, 0.9, 1.5])
    # Bisection for water level w = 1/nu such that sum(max(0, w - alpha)) = 1
    lo, hi = 0.0, 5.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if np.sum(np.maximum(0.0, mid - alpha)) < 1.0:
            lo = mid
        else:
            hi = mid
    w = 0.5 * (lo + hi)
    x_star = np.maximum(0.0, w - alpha)
    assert np.isclose(np.sum(x_star), 1.0)
    print(f"[PASS] Water-filling optimal allocation: {np.round(x_star, 4)}")


if __name__ == "__main__":
    verify_gd_vs_momentum()
    verify_kkt_quadratic()
    verify_water_filling()
