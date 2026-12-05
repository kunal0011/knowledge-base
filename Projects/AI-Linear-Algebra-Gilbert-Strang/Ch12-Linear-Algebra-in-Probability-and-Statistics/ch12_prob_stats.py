"""Chapter 12 Lab: Sample Covariance, Linear Transform, Weighted LS & Kalman Filter."""
import numpy as np


def verify_ch12() -> None:
    # Type 1: Sample covariance & linear transform
    X = np.array([[1.0, 3.0, 5.0], [2.0, 4.0, 0.0]])
    S = np.cov(X, ddof=1)
    assert np.allclose(S, [[4.0, -2.0], [-2.0, 4.0]])
    A = np.array([[1.0, 1.0], [1.0, -1.0]])
    assert np.allclose(A @ S @ A.T, np.diag([4.0, 12.0]))

    # Type 2 & 3: Weighted LS & Kalman update equivalence
    A_w = np.array([[1.0], [1.0]])
    b_w = np.array([10.0, 14.0])
    W = np.diag([1.0, 0.25])
    x_wls = np.linalg.solve(A_w.T @ W @ A_w, A_w.T @ W @ b_w)[0]
    var_wls = 1.0 / (A_w.T @ W @ A_w)[0, 0]

    P0, x0, R = 1.0, 10.0, 4.0
    K = P0 / (P0 + R)
    x1 = x0 + K * (14.0 - x0)
    P1 = (1.0 - K) * P0
    assert np.isclose(x_wls, x1) and np.isclose(x1, 10.8)
    assert np.isclose(var_wls, P1) and np.isclose(P1, 0.8)
    print("[PASS] Chapter 12: Covariance, Weighted LS & Kalman Filter verified")


if __name__ == "__main__":
    verify_ch12()
