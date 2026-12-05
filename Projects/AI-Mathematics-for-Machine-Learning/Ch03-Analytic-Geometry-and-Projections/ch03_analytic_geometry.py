"""Chapter 3 Lab: Analytic Geometry, SPD Inner Products, Gram-Schmidt, Projections & RoPE."""
import numpy as np


def verify_projection_and_pythagoras() -> None:
    B = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])
    x = np.array([6.0, 0.0, 0.0])
    P = B @ np.linalg.inv(B.T @ B) @ B.T
    proj = P @ x
    resid = x - proj

    assert np.allclose(proj, [5.0, 2.0, -1.0])
    assert np.allclose(P @ P, P)
    assert np.allclose(P.T, P)
    assert np.isclose(np.trace(P), 2.0)
    assert np.isclose(np.linalg.norm(x)**2, np.linalg.norm(proj)**2 + np.linalg.norm(resid)**2)
    print(f"[PASS] Orthogonal projection verified; min distance = {np.linalg.norm(resid):.4f}")


def verify_gram_schmidt() -> None:
    X = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    Q, _ = np.linalg.qr(X)
    assert np.allclose(Q.T @ Q, np.eye(2))
    print("[PASS] Gram-Schmidt / QR orthonormal basis verified")


def verify_rope_relative_rotation() -> None:
    def rot(theta: float) -> np.ndarray:
        c, s = np.cos(theta), np.sin(theta)
        return np.array([[c, -s], [s, c]])

    q = np.array([1.2, -0.7])
    k = np.array([0.4, 1.5])
    theta = 0.37
    dot_mn = (rot(5 * theta) @ q) @ (rot(2 * theta) @ k)
    dot_shift = (rot(12 * theta) @ q) @ (rot(9 * theta) @ k)
    assert np.isclose(dot_mn, dot_shift)
    print("[PASS] RoPE relative position invariance (5-2 == 12-9) verified")


if __name__ == "__main__":
    verify_projection_and_pythagoras()
    verify_gram_schmidt()
    verify_rope_relative_rotation()
