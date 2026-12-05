"""Chapter 1 Lab: Vectors, Dot Products, Inequalities & Difference/Sum Matrices."""
import numpy as np


def verify_ch01() -> None:
    # Type 2: Dot product & angle
    v = np.array([1.0, -2.0, 2.0])
    w = np.array([3.0, 0.0, -4.0])
    assert np.isclose(np.linalg.norm(v), 3.0)
    assert np.isclose(np.linalg.norm(w), 5.0)
    assert np.isclose(np.dot(v, w), -5.0)

    # Type 4: Column & Row picture
    A = np.array([[2.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 2.0]])
    x = np.array([1.0, 2.0, 3.0])
    assert np.allclose(A @ x, [0.0, 0.0, 4.0])

    # Type 5: Difference matrix & Sum matrix inverse
    D = np.array([[1.0, 0.0, 0.0], [-1.0, 1.0, 0.0], [0.0, -1.0, 1.0]])
    S = np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
    b = np.array([4.0, -1.0, 5.0])
    assert np.allclose(D @ S, np.eye(3))
    assert np.allclose(S @ b, [4.0, 3.0, 8.0])
    print("[PASS] Chapter 1: All vector & matrix numericals verified")


if __name__ == "__main__":
    verify_ch01()
