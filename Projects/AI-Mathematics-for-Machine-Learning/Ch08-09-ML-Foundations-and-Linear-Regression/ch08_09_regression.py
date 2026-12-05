"""Chapters 8-9 Lab: Normal Equations, Bayesian Linear Regression, Dual Ridge & Residual Bias."""
import numpy as np


def verify_bayesian_linear_regression() -> None:
    Phi = np.array([[1.0], [2.0]])
    y = np.array([2.0, 3.0])
    sigma2 = 1.0
    S0_inv = np.eye(1)
    m0 = np.zeros(1)

    SN = np.linalg.inv(S0_inv + (Phi.T @ Phi) / sigma2)
    mN = SN @ (S0_inv @ m0 + (Phi.T @ y) / sigma2)
    assert np.allclose(SN, [[1.0 / 6.0]])
    assert np.allclose(mN, [4.0 / 3.0])

    phi_star = np.array([3.0])
    pred_mean = float(phi_star @ mN)
    pred_var = float(phi_star @ SN @ phi_star + sigma2)
    assert np.isclose(pred_mean, 4.0)
    assert np.isclose(pred_var, 2.5)
    print(f"[PASS] Bayesian LR predictive at x*=3: N({pred_mean:.2f}, {pred_var:.2f})")


def verify_primal_dual_ridge_equivalence() -> None:
    rng = np.random.default_rng(9)
    Phi = rng.normal(size=(15, 40))  # N=15 < K=40
    y = rng.normal(size=15)
    lam = 0.8

    theta_primal = np.linalg.solve(Phi.T @ Phi + lam * np.eye(40), Phi.T @ y)
    theta_dual = Phi.T @ np.linalg.solve(Phi @ Phi.T + lam * np.eye(15), y)
    assert np.allclose(theta_primal, theta_dual)
    print("[PASS] Primal and Dual (Kernel) Ridge solutions match identically")


def verify_mle_variance_bias() -> None:
    rng = np.random.default_rng(101)
    N, K, sigma2 = 30, 6, 4.0
    Phi = rng.normal(size=(N, K))
    theta_true = rng.normal(size=K)
    P = Phi @ np.linalg.inv(Phi.T @ Phi) @ Phi.T

    trials = 4000
    rss = []
    for _ in range(trials):
        y = Phi @ theta_true + rng.normal(0.0, np.sqrt(sigma2), size=N)
        r = y - P @ y
        rss.append(np.dot(r, r))
    emp_mle_var = np.mean(rss) / N
    expected = ((N - K) / N) * sigma2
    assert np.isclose(emp_mle_var, expected, atol=0.1)
    print(f"[PASS] E[sigma_MLE^2] = {emp_mle_var:.3f} vs theoretical (N-K)/N * sigma^2 = {expected:.3f}")


if __name__ == "__main__":
    verify_bayesian_linear_regression()
    verify_primal_dual_ridge_equivalence()
    verify_mle_variance_bias()
