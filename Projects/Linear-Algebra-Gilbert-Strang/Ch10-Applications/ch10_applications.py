"""Chapter 10 Lab: Graph Laplacian, Markov Steady State & Homogeneous Graphics."""
import numpy as np


def verify_ch10() -> None:
    # Type 1: Graph Laplacian
    A = np.array([[-1.0, 1.0, 0.0], [0.0, -1.0, 1.0], [-1.0, 0.0, 1.0]])
    L = A.T @ A
    assert np.allclose(L, [[2.0, -1.0, -1.0], [-1.0, 2.0, -1.0], [-1.0, -1.0, 2.0]])
    assert np.allclose(L @ np.ones(3), 0.0)

    # Type 2: Markov steady state
    M = np.array([[0.8, 0.3], [0.2, 0.7]])
    x_inf = np.array([0.6, 0.4])
    assert np.allclose(M @ x_inf, x_inf)
    assert np.allclose(np.linalg.matrix_power(M, 2) @ [1.0, 0.0], [0.7, 0.3])

    # Type 4: Homogeneous graphics
    T = np.array([[1.0, 0.0, 3.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]])
    R = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    p = np.array([2.0, 0.0, 1.0])
    assert np.allclose((T @ R) @ p, [3.0, 3.0, 1.0])
    print("[PASS] Chapter 10: Graph Laplacian, Markov & Graphics verified")


if __name__ == "__main__":
    verify_ch10()
