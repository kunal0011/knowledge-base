"""Module 05 PyTorch Lab: 1D Kalman Filter Predict & Update Verification."""
import torch

def verify_kalman_1d():
    A, Q, C, R = 1.0, 2.0, 1.0, 6.0
    mu, var = 4.0, 1.0
    # Predict
    mu_pred = A * mu
    var_pred = (A ** 2) * var + Q
    # Update with y = 12
    y = 12.0
    K = (var_pred * C) / (C * var_pred * C + R)
    mu_upd = mu_pred + K * (y - C * mu_pred)
    var_upd = (1.0 - K * C) * var_pred
    assert abs(K - 1.0 / 3.0) < 1e-6
    assert abs(mu_upd - 20.0 / 3.0) < 1e-6
    assert abs(var_upd - 2.0) < 1e-6
    print(f"[PASS] Kalman 1D: K={K:.4f}, mu={mu_upd:.4f}, var={var_upd:.4f}")

if __name__ == "__main__":
    verify_kalman_1d()
