"""Chapter 3 Lab: RREF, Nullspace, Complete Solution & Four Fundamental Subspaces."""
import numpy as np


def verify_ch03() -> None:
    A = np.array([[1.0, 2.0, 2.0, 2.0],
                  [2.0, 4.0, 6.0, 8.0],
                  [3.0, 6.0, 8.0, 10.0]])
    b = np.array([1.0, 5.0, 6.0])
    xp = np.array([-2.0, 0.0, 1.5, 0.0])
    s1 = np.array([-2.0, 1.0, 0.0, 0.0])
    s2 = np.array([2.0, 0.0, -2.0, 1.0])
    y_left = np.array([-1.0, -1.0, 1.0])

    assert np.linalg.matrix_rank(A) == 2
    assert np.allclose(A @ s1, 0.0)
    assert np.allclose(A @ s2, 0.0)
    assert np.allclose(A @ (xp + 3.0 * s1 - 1.5 * s2), b)
    assert np.allclose(y_left @ A, 0.0)

    # Type 4: Rank-1 outer product
    u = np.array([[2.0], [3.0]])
    v = np.array([[1.0, 3.0, -2.0]])
    A1 = u @ v
    assert np.linalg.matrix_rank(A1) == 1
    print("[PASS] Chapter 3: Four subspaces, RREF & complete solution verified")


if __name__ == "__main__":
    verify_ch03()
