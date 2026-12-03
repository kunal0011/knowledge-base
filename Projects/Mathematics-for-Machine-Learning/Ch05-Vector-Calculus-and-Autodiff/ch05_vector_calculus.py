"""Chapter 5 Lab: Matrix Gradients, Reverse-Mode Backprop, Normalization Jacobian & Log-Sum-Exp Hessian."""
import numpy as np


def verify_reverse_mode_ad() -> None:
    x1, x2 = np.pi / 2.0, 2.0
    a = x1 * x2
    b = np.sin(x1)
    c = a + b
    L = c**2

    # Reverse pass
    c_bar = 2.0 * c
    a_bar, b_bar = c_bar, c_bar
    x2_bar = a_bar * x1
    x1_bar = a_bar * x2 + b_bar * np.cos(x1)

    # Finite-difference check
    eps = 1e-6
    def f(u1: float, u2: float) -> float:
        return (u1 * u2 + np.sin(u1)) ** 2

    fd_x1 = (f(x1 + eps, x2) - f(x1 - eps, x2)) / (2 * eps)
    fd_x2 = (f(x1, x2 + eps) - f(x1, x2 - eps)) / (2 * eps)
    assert np.isclose(L, (np.pi + 1.0) ** 2)
    assert np.isclose(x1_bar, fd_x1, atol=1e-6)
    assert np.isclose(x2_bar, fd_x2, atol=1e-6)
    print("[PASS] Reverse-mode AD matches finite-difference gradients")


def verify_unit_norm_jacobian() -> None:
    x = np.array([3.0, -4.0, 12.0])
    norm = np.linalg.norm(x)
    J = (np.eye(3) - np.outer(x, x) / (norm**2)) / norm
    assert np.allclose(J @ x, 0.0)
    print("[PASS] Unit-normalization Jacobian satisfies J @ x = 0")


def verify_logsumexp_hessian() -> None:
    z = np.array([1.0, 2.5, -0.5, 0.3])
    e = np.exp(z - np.max(z))
    p = e / np.sum(e)
    H = np.diag(p) - np.outer(p, p)
    eigvals = np.linalg.eigvalsh(H)
    assert np.all(eigvals >= -1e-12)
    print(f"[PASS] Log-sum-exp Hessian is PSD; min eigenvalue = {eigvals.min():.2e}")


if __name__ == "__main__":
    verify_reverse_mode_ad()
    verify_unit_norm_jacobian()
    verify_logsumexp_hessian()
