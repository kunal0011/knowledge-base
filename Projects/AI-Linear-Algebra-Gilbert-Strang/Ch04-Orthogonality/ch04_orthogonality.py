"""Chapter 4 Lab: Projections, Least Squares Line Fit, Gram-Schmidt & QR."""
import numpy as np


def verify_ch04() -> None:
    # Type 1: Line projection
    a = np.array([[1.0], [1.0], [1.0]])
    b1 = np.array([1.0, 2.0, 2.0])
    P = (a @ a.T) / (a.T @ a).item()
    assert np.allclose(P @ P, P)
    assert np.allclose(P @ b1, [5/3, 5/3, 5/3])

    # Type 2: Least squares line fit
    A2 = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])
    b2 = np.array([1.0, 1.0, 3.0])
    x_hat = np.linalg.solve(A2.T @ A2, A2.T @ b2)
    assert np.allclose(x_hat, [2/3, 1.0])
    e = b2 - A2 @ x_hat
    assert np.isclose(np.dot(e, e), 2/3)

    # Type 3 & 4: QR & R x_hat = Q^T b
    A3 = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    Q = np.column_stack([
        np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0),
        np.array([1.0, -1.0, 2.0]) / np.sqrt(6.0),
    ])
    R = np.array([[np.sqrt(2.0), 1.0 / np.sqrt(2.0)], [0.0, np.sqrt(6.0) / 2.0]])
    assert np.allclose(Q.T @ Q, np.eye(2))
    assert np.allclose(Q @ R, A3)
    b4 = np.array([2.0, 0.0, 2.0])
    x4 = np.linalg.solve(R, Q.T @ b4)
    assert np.allclose(x4, [0.0, 2.0])
    print("[PASS] Chapter 4: Projections, Least Squares & QR verified")


if __name__ == "__main__":
    verify_ch04()
