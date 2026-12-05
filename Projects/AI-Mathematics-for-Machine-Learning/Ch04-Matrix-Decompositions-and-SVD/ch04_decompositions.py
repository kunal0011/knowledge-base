"""Chapter 4 Lab: Cholesky, Spectral Theorem, SVD, Eckart-Young & Tikhonov Filtering."""
import numpy as np


def verify_cholesky() -> None:
    A = np.array([[9.0, 6.0, -3.0],
                  [6.0, 20.0, 2.0],
                  [-3.0, 2.0, 6.0]])
    L = np.linalg.cholesky(A)
    expected_L = np.array([[3.0, 0.0, 0.0],
                           [2.0, 4.0, 0.0],
                           [-1.0, 1.0, 2.0]])
    assert np.allclose(L, expected_L)
    assert np.allclose(L @ L.T, A)
    print("[PASS] Cholesky L @ L^T = A verified")


def verify_eckart_young() -> None:
    rng = np.random.default_rng(7)
    U_rand, _ = np.linalg.qr(rng.normal(size=(64, 64)))
    V_rand, _ = np.linalg.qr(rng.normal(size=(48, 48)))
    s = np.concatenate([np.linspace(10.0, 5.0, 6), np.full(42, 0.05)])
    S = np.zeros((64, 48))
    np.fill_diagonal(S, s)
    A = U_rand @ S @ V_rand.T

    U, sigma, Vt = np.linalg.svd(A, full_matrices=False)
    k = 6
    A_k = (U[:, :k] * sigma[:k]) @ Vt[:k, :]
    err_2 = np.linalg.norm(A - A_k, ord=2)
    err_f = np.linalg.norm(A - A_k, ord="fro")
    assert np.isclose(err_2, sigma[k])
    assert np.isclose(err_f, np.sqrt(np.sum(sigma[k:] ** 2)))
    print(f"[PASS] Eckart-Young verified: ||A - A_6||_2={err_2:.4f}, ||A - A_6||_F={err_f:.4f}")


def verify_tikhonov_svd() -> None:
    rng = np.random.default_rng(11)
    A = rng.normal(size=(20, 5))
    b = rng.normal(size=20)
    lam = 0.5
    x_direct = np.linalg.solve(A.T @ A + lam * np.eye(5), A.T @ b)

    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    x_svd = Vt.T @ ((s / (s**2 + lam)) * (U.T @ b))
    assert np.allclose(x_direct, x_svd)
    print("[PASS] Tikhonov Ridge solution matches SVD spectral filter")


if __name__ == "__main__":
    verify_cholesky()
    verify_eckart_young()
    verify_tikhonov_svd()
