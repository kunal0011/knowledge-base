"""Sutton & Barto Ch 9-11 Lab: Semi-Gradient Linear TD(0) & Off-Policy Divergence."""
import numpy as np


def verify_ch09_11() -> None:
    w = np.array([1.0, 2.0])
    x_t, x_next = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    delta = 3.0 + 0.5 * (w @ x_next) - (w @ x_t)
    w_new = w + 0.1 * delta * x_t
    assert np.allclose(w_new, [1.3, 2.0])
    print(f"[PASS] Sutton-Barto Ch 9-11: Semi-gradient TD(0) w_new={w_new}")


if __name__ == "__main__":
    verify_ch09_11()
