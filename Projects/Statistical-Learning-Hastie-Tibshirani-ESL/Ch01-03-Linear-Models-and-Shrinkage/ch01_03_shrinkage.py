"""ESL Ch 1-3 Lab: Ridge SVD Shrinkage, Effective DoF & Orthonormal Lasso."""
import numpy as np


def verify_ch01_03() -> None:
    rng = np.random.default_rng(13)
    U, _ = np.linalg.qr(rng.normal(size=(20, 2)))
    V, _ = np.linalg.qr(rng.normal(size=(2, 2)))
    X = U @ np.diag([4.0, 1.0]) @ V.T
    lam = 3.0
    H_ridge = X @ np.linalg.inv(X.T @ X + lam * np.eye(2)) @ X.T
    df_lam = float(np.trace(H_ridge))
    assert np.isclose(df_lam, 16.0 / 19.0 + 1.0 / 4.0)
    print(f"[PASS] ESL Ch 1-3: Ridge effective DoF = {df_lam:.4f} verified")


if __name__ == "__main__":
    verify_ch01_03()
