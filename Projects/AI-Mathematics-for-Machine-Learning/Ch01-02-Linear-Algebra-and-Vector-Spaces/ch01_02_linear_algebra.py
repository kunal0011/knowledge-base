"""Chapters 1-2 Lab: Linear Algebra, RREF, Null Space, Change of Basis & Left Inverse."""
import numpy as np


def verify_affine_solution_space() -> None:
    A = np.array([[1.0, 2.0, -1.0, 3.0],
                  [2.0, 4.0, -1.0, 7.0],
                  [-1.0, -2.0, 2.0, -2.0]])
    b = np.array([2.0, 5.0, -1.0])
    xp = np.array([3.0, 0.0, 1.0, 0.0])
    v1 = np.array([-2.0, 1.0, 0.0, 0.0])
    v2 = np.array([-4.0, 0.0, -1.0, 1.0])

    assert np.allclose(A @ xp, b)
    assert np.allclose(A @ v1, 0.0)
    assert np.allclose(A @ v2, 0.0)
    for s, t in [(1.5, -2.0), (-3.0, 4.2)]:
        assert np.allclose(A @ (xp + s * v1 + t * v2), b)
    rank = np.linalg.matrix_rank(A)
    assert rank == 2
    print(f"[PASS] Affine solution verified: rank={rank}, nullity={A.shape[1] - rank}")


def verify_change_of_basis() -> None:
    A = np.array([[1.0, 2.0], [2.0, 1.0]])
    P = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2.0)
    A_tilde = P.T @ A @ P
    assert np.allclose(A_tilde, np.diag([3.0, -1.0]))
    print("[PASS] Change of basis diagonalizes symmetric matrix A -> diag(3, -1)")


def verify_left_inverse() -> None:
    rng = np.random.default_rng(42)
    A = rng.normal(size=(5, 3))
    assert np.linalg.matrix_rank(A) == 3
    A_left = np.linalg.inv(A.T @ A) @ A.T
    assert np.allclose(A_left @ A, np.eye(3))
    print("[PASS] Left inverse (A^T A)^-1 A^T satisfies A_left @ A = I_3")


if __name__ == "__main__":
    verify_affine_solution_space()
    verify_change_of_basis()
    verify_left_inverse()
