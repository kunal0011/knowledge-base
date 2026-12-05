"""Chapter 6 Lab: Gaussian Conditioning, Exponential Family Cumulants & Change of Variables."""
import numpy as np


def verify_gaussian_conditioning() -> None:
    mu = np.array([1.0, 2.0])
    Sigma = np.array([[4.0, 2.0], [2.0, 4.0]])
    x2 = 4.0
    mu_1_given_2 = mu[0] + Sigma[0, 1] * (1.0 / Sigma[1, 1]) * (x2 - mu[1])
    var_1_given_2 = Sigma[0, 0] - Sigma[0, 1] * (1.0 / Sigma[1, 1]) * Sigma[1, 0]
    assert np.isclose(mu_1_given_2, 2.0)
    assert np.isclose(var_1_given_2, 3.0)
    print(f"[PASS] Gaussian conditional X1|X2=4 ~ N({mu_1_given_2:.1f}, {var_1_given_2:.1f})")


def verify_exponential_family_cumulants() -> None:
    theta = 1.2
    A = lambda t: np.log1p(np.exp(t))
    eps = 1e-4
    dA = (A(theta + eps) - A(theta - eps)) / (2 * eps)
    d2A = (A(theta + eps) - 2 * A(theta) + A(theta - eps)) / (eps**2)
    mu = 1.0 / (1.0 + np.exp(-theta))
    assert np.isclose(dA, mu, atol=1e-6)
    assert np.isclose(d2A, mu * (1.0 - mu), atol=1e-5)
    print("[PASS] Exponential family log-partition derivatives match mean & variance")


def verify_change_of_variables_sampling() -> None:
    rng = np.random.default_rng(123)
    X = rng.normal(0.0, 1.0, size=(100000, 2))
    Y1 = X[:, 0] + X[:, 1]
    Y2 = X[:, 0] - X[:, 1]
    assert np.isclose(np.var(Y1), 2.0, atol=0.05)
    assert np.isclose(np.var(Y2), 2.0, atol=0.05)
    assert np.isclose(np.cov(Y1, Y2)[0, 1], 0.0, atol=0.05)
    print("[PASS] 2D linear transform Y=(X1+X2, X1-X2) produces independent N(0, 2) vars")


if __name__ == "__main__":
    verify_gaussian_conditioning()
    verify_exponential_family_cumulants()
    verify_change_of_variables_sampling()
