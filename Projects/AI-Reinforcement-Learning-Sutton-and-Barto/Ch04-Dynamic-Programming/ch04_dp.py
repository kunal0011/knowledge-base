"""Sutton & Barto Ch 4 Lab: Value Iteration Contraction."""
import numpy as np


def verify_ch04() -> None:
    V = np.zeros(2)
    gamma = 0.9
    for k in range(200):
        V_new = np.array([max(1.0 + gamma * V[0], 0.0 + gamma * V[1]), 3.0 + gamma * V[0]])
        if k == 0:
            assert np.allclose(V_new, [1.0, 3.0])
        elif k == 1:
            assert np.allclose(V_new, [2.7, 3.9])
        V = V_new
    assert np.allclose(V, [2.7 / 0.19, 3.0 / 0.19], atol=1e-6)
    print(f"[PASS] Sutton-Barto Ch 4: Value Iteration converged to v*={np.round(V, 3)}")


if __name__ == "__main__":
    verify_ch04()
