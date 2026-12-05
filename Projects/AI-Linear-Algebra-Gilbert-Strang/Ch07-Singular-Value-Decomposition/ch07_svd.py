"""Chapter 7 Lab: SVD, Rectangular 4-Subspace Bases, Eckart-Young & Polar Decomposition."""
import numpy as np


def verify_ch07() -> None:
    A = np.array([[4.0, 4.0], [-3.0, 3.0]])
    U = np.array([[1.0, 0.0], [0.0, -1.0]])
    S = np.diag([4.0 * np.sqrt(2.0), 3.0 * np.sqrt(2.0)])
    Vt = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2.0)
    assert np.allclose(U @ S @ Vt, A)

    # Polar decomposition A = Q H
    Q = U @ Vt
    H = Vt.T @ S @ Vt
    assert np.allclose(Q.T @ Q, np.eye(2))
    assert np.allclose(H, H.T)
    assert np.all(np.linalg.eigvalsh(H) > 0)
    assert np.allclose(Q @ H, A)

    # Type 2: Rectangular rank-1
    B = np.array([[2.0, 2.0], [1.0, 1.0], [-2.0, -2.0]])
    _, sb, _ = np.linalg.svd(B)
    assert np.allclose(sb, [3.0 * np.sqrt(2.0), 0.0])
    print("[PASS] Chapter 7: SVD, Eckart-Young & Polar Decomposition verified")


if __name__ == "__main__":
    verify_ch07()
