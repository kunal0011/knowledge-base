"""Goodfellow Ch 13-15 Lab: PPCA Covariance & Contractive Autoencoder Penalty."""
import numpy as np


def main() -> None:
    # Numerical 1: PPCA Marginal Covariance
    W = np.array([[2.0], [1.0]])
    sigma2 = 0.5
    C = W @ W.T + sigma2 * np.eye(2)
    eigvals = np.linalg.eigvalsh(C)
    print(f"PPCA C:\n{C}\neigenvalues = {eigvals}")
    assert np.allclose(eigvals, [0.5, 5.5])

    # Numerical 2: CAE Jacobian Frobenius Norm
    w = np.array([2.0, -1.0])
    x = np.array([0.5, 1.0])
    a = float(w @ x)
    h = 1.0 / (1.0 + np.exp(-a))
    jac = h * (1.0 - h) * w
    cae_penalty = float(np.sum(jac**2))
    print(f"CAE Jacobian = {jac}, ||J||_F^2 = {cae_penalty:.4f}")
    assert np.isclose(cae_penalty, 0.3125)
    print("Ch13-15 verification passed!")


if __name__ == "__main__":
    main()
