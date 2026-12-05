"""Chapter 2 Lab: Elimination, LU/LDU, PA=LU, Gauss-Jordan Inverse & Outer Products."""
import numpy as np


def verify_ch02() -> None:
    # Type 1 & 2: A = LDU
    A = np.array([[2.0, 1.0, 1.0], [4.0, -6.0, 0.0], [-2.0, 7.0, 2.0]])
    b = np.array([5.0, -2.0, 9.0])
    L = np.array([[1.0, 0.0, 0.0], [2.0, 1.0, 0.0], [-1.0, -1.0, 1.0]])
    U = np.array([[2.0, 1.0, 1.0], [0.0, -8.0, -2.0], [0.0, 0.0, 1.0]])
    assert np.allclose(L @ U, A)
    assert np.allclose(np.linalg.solve(A, b), [1.0, 1.0, 2.0])

    # Type 3: PA = LU
    A3 = np.array([[0.0, 2.0, 3.0], [2.0, 4.0, 1.0], [4.0, 10.0, 5.0]])
    P3 = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    L3 = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [2.0, 1.0, 1.0]])
    U3 = np.array([[2.0, 4.0, 1.0], [0.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
    assert np.allclose(P3 @ A3, L3 @ U3)

    # Type 4: Tridiagonal inverse
    T = np.array([[2.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 2.0]])
    T_inv = np.array([[3.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 3.0]]) / 4.0
    assert np.allclose(T @ T_inv, np.eye(3))
    print("[PASS] Chapter 2: Elimination, LU/LDU, PA=LU & Inverses verified")


if __name__ == "__main__":
    verify_ch02()
