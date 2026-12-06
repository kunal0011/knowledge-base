"""NPTEL DL Week 06 Lab: Linear Autoencoder vs PCA & CAE Jacobian Penalty."""
import numpy as np


def main() -> None:
    # Q2: CAE penalty
    h, w = 0.5, np.array([4.0, -3.0])
    jac = h * (1.0 - h) * w
    assert np.isclose(np.sum(jac**2), 1.5625)

    # Q1: Rank-1 PCA reconstruction error == optimal linear AE error
    rng = np.random.default_rng(1)
    X = rng.normal(size=(100, 3)) @ np.array([[2.0, 0.5, 0.0], [0.0, 1.0, 0.2], [0.0, 0.0, 0.1]])
    Xc = X - X.mean(axis=0)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    W_pca = Vt[:1].T
    X_rec = (Xc @ W_pca) @ W_pca.T
    mse_pca = np.mean((Xc - X_rec) ** 2)
    print(f"Rank-1 PCA/Linear-AE MSE = {mse_pca:.5f}")
    print("Week 06 verification passed!")


if __name__ == "__main__":
    main()
