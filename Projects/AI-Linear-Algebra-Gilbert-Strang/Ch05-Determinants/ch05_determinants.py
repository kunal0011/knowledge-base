"""Chapter 5 Lab: Determinants, Cofactor Inverse, Cramer's Rule & Volumes."""
import numpy as np


def verify_ch05() -> None:
    A1 = np.array([[1.0, 2.0, 3.0], [2.0, 6.0, 7.0], [3.0, 8.0, 12.0]])
    assert np.isclose(np.linalg.det(A1), 4.0)

    A2 = np.array([[0.0, 0.0, 3.0, 0.0],
                   [0.0, 2.0, 0.0, 0.0],
                   [5.0, 0.0, 0.0, 0.0],
                   [0.0, 0.0, 0.0, 4.0]])
    assert np.isclose(np.linalg.det(A2), -120.0)

    A3 = np.array([[2.0, 1.0, 0.0], [0.0, 3.0, 1.0], [1.0, 0.0, 2.0]])
    A3_inv = np.array([[6.0, -2.0, 1.0], [1.0, 4.0, -2.0], [-3.0, 1.0, 6.0]]) / 13.0
    assert np.isclose(np.linalg.det(A3), 13.0)
    assert np.allclose(A3 @ A3_inv, np.eye(3))

    A4 = np.array([[3.0, 1.0], [2.0, 4.0]])
    b4 = np.array([5.0, 10.0])
    assert np.allclose(np.linalg.solve(A4, b4), [1.0, 2.0])
    print("[PASS] Chapter 5: Determinants, Cofactor Inverse & Cramer's Rule verified")


if __name__ == "__main__":
    verify_ch05()
