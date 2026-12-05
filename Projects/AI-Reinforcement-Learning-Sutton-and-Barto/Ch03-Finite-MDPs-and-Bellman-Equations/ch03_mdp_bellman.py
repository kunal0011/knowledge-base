"""Sutton & Barto Ch 3 Lab: Exact Bellman Matrix Inversion."""
import numpy as np


def verify_ch03() -> None:
    P = np.array([[0.5, 0.5], [1.0, 0.0]])
    r = np.array([1.0, 4.0])
    gamma = 0.5
    v = np.linalg.solve(np.eye(2) - gamma * P, r)
    assert np.allclose(v, [3.2, 5.6])
    print(f"[PASS] Sutton-Barto Ch 3: Exact Bellman v_pi = {v}")


if __name__ == "__main__":
    verify_ch03()
