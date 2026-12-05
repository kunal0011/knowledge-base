"""Chapter 6 Lab: Diagonalization, Fibonacci, ODEs, Spectral Theorem & Positive Definiteness."""
import numpy as np


def verify_ch06() -> None:
    # Type 1: A^5
    A1 = np.array([[3.0, 1.0], [0.0, 2.0]])
    assert np.allclose(np.linalg.matrix_power(A1, 5), [[243.0, 211.0], [0.0, 32.0]])

    # Type 2: Fibonacci F_6 = 8
    lam1 = (1.0 + np.sqrt(5.0)) / 2.0
    lam2 = (1.0 - np.sqrt(5.0)) / 2.0
    F6 = (lam1**6 - lam2**6) / np.sqrt(5.0)
    assert np.isclose(F6, 8.0)

    # Type 4: Spectral Theorem
    A4 = np.array([[1.0, 2.0], [2.0, 1.0]])
    Q = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2.0)
    assert np.allclose(Q @ np.diag([3.0, -1.0]) @ Q.T, A4)

    # Type 5: Positive definite check at c = 3 (< sqrt(10)) vs c = 4 (> sqrt(10))
    for c, expected_pd in [(3.0, True), (4.0, False)]:
        M = np.array([[2.0, 4.0, 0.0], [4.0, 10.0, c], [0.0, c, 5.0]])
        is_pd = bool(np.all(np.linalg.eigvalsh(M) > 0))
        assert is_pd == expected_pd
    print("[PASS] Chapter 6: Eigenvalues, Diagonalization, Spectral Theorem & PD verified")


if __name__ == "__main__":
    verify_ch06()
