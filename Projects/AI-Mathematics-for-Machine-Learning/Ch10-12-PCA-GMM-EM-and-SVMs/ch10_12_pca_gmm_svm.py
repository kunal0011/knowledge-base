"""Chapters 10-12 Lab: High-Dim PCA Trick, GMM EM Monotonicity & SVM Dual/Kernel Verification."""
import numpy as np


def verify_high_dim_pca_trick() -> None:
    rng = np.random.default_rng(21)
    N, D = 20, 200
    X = rng.normal(size=(N, D))
    X -= X.mean(axis=0, keepdims=True)

    # Direct covariance S = (1/N) X^T X
    S = (X.T @ X) / N
    eigvals_d, eigvecs_d = np.linalg.eigh(S)
    top_val_d = eigvals_d[-1]
    top_vec_d = eigvecs_d[:, -1]

    # Dual Gram matrix G = (1/N) X X^T
    G = (X @ X.T) / N
    eigvals_n, eigvecs_n = np.linalg.eigh(G)
    top_val_n = eigvals_n[-1]
    v = X.T @ eigvecs_n[:, -1]
    top_vec_n = v / np.linalg.norm(v)

    assert np.isclose(top_val_d, top_val_n)
    assert np.isclose(abs(np.dot(top_vec_d, top_vec_n)), 1.0)
    print(f"[PASS] High-dim PCA trick matches direct covariance (top eigval={top_val_n:.4f})")


def verify_gmm_em_monotonicity() -> None:
    rng = np.random.default_rng(77)
    X = np.vstack([rng.normal(-2.0, 0.6, size=(60, 1)), rng.normal(2.5, 0.7, size=(60, 1))])
    pi = np.array([0.5, 0.5])
    mu = np.array([-0.5, 0.5])
    var = np.array([1.0, 1.0])

    def log_lik() -> float:
        p = np.zeros(len(X))
        for k in range(2):
            p += pi[k] * np.exp(-0.5 * ((X[:, 0] - mu[k]) ** 2) / var[k]) / np.sqrt(2 * np.pi * var[k])
        return float(np.sum(np.log(p)))

    lls = [log_lik()]
    for _ in range(15):
        # E-step
        resp = np.zeros((len(X), 2))
        for k in range(2):
            resp[:, k] = pi[k] * np.exp(-0.5 * ((X[:, 0] - mu[k]) ** 2) / var[k]) / np.sqrt(2 * np.pi * var[k])
        resp /= resp.sum(axis=1, keepdims=True)
        # M-step
        Nk = resp.sum(axis=0)
        pi = Nk / len(X)
        mu = (resp.T @ X[:, 0]) / Nk
        for k in range(2):
            var[k] = np.sum(resp[:, k] * ((X[:, 0] - mu[k]) ** 2)) / Nk[k] + 1e-6
        lls.append(log_lik())

    assert all(lls[i + 1] >= lls[i] - 1e-10 for i in range(len(lls) - 1))
    print(f"[PASS] GMM EM log-likelihood monotonically increased: {lls[0]:.2f} -> {lls[-1]:.2f}")


def verify_poly_kernel_explicit_map() -> None:
    x = np.array([1.5, -2.0])
    z = np.array([-0.5, 3.0])
    k_val = (np.dot(x, z) + 1.0) ** 2
    phi = lambda u: np.array([u[0]**2, u[1]**2, np.sqrt(2)*u[0]*u[1], np.sqrt(2)*u[0], np.sqrt(2)*u[1], 1.0])
    assert np.isclose(k_val, np.dot(phi(x), phi(z)))
    print("[PASS] Quadratic kernel (x^T z + 1)^2 matches explicit 6D feature map")


if __name__ == "__main__":
    verify_high_dim_pca_trick()
    verify_gmm_em_monotonicity()
    verify_poly_kernel_explicit_map()
