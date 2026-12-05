"""Chapter 8 Lab: Differentiation Matrix, Similarity & Moore-Penrose Pseudoinverse."""
import numpy as np


def verify_ch08() -> None:
    # Type 1: Differentiation matrix
    D = np.array([[0.0, 1.0, 0.0, 0.0],
                  [0.0, 0.0, 2.0, 0.0],
                  [0.0, 0.0, 0.0, 3.0]])
    c = np.array([5.0, 2.0, 0.0, -4.0])
    assert np.allclose(D @ c, [2.0, 0.0, -12.0])

    # Type 2: Similarity B = M^-1 A M
    A = np.array([[4.0, -2.0], [1.0, 1.0]])
    M = np.array([[2.0, 1.0], [1.0, 1.0]])
    B = np.linalg.inv(M) @ A @ M
    assert np.allclose(B, np.diag([3.0, 2.0]))

    # Type 3: Pseudoinverse A+
    A3 = np.array([[2.0, 2.0], [1.0, 1.0], [-2.0, -2.0]])
    A3_pinv = np.array([[2.0, 1.0, -2.0], [2.0, 1.0, -2.0]]) / 18.0
    assert np.allclose(np.linalg.pinv(A3), A3_pinv)
    b3 = np.array([6.0, 3.0, 0.0])
    assert np.allclose(A3_pinv @ b3, [5.0 / 6.0, 5.0 / 6.0])
    print("[PASS] Chapter 8: Linear Transformations, Similarity & Pseudoinverse verified")


if __name__ == "__main__":
    verify_ch08()
