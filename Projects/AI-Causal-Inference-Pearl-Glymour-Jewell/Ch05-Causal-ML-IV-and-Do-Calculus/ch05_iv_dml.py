"""Pearl Ch 5 Lab: Instrumental Variables (2SLS/Wald) & Double ML Orthogonalization."""
import numpy as np


def main() -> None:
    rng = np.random.default_rng(99)
    n = 50000

    # Numerical 1: IV / 2SLS with unobserved confounder U
    U = rng.normal(size=n)
    Z = rng.normal(size=n)
    X = 0.8 * Z + 1.5 * U + 0.3 * rng.normal(size=n)
    Y = 2.5 * X + 2.0 * U + 0.3 * rng.normal(size=n)  # True causal effect = 2.5

    naive_slope = np.cov(X, Y)[0, 1] / np.var(X)
    iv_slope = np.cov(Z, Y)[0, 1] / np.cov(Z, X)[0, 1]
    print(f"Naive OLS (confounded) = {naive_slope:.3f}, IV estimate = {iv_slope:.3f} (true 2.5)")
    assert naive_slope > 3.2 and abs(iv_slope - 2.5) < 0.05

    # Numerical 2: Frisch-Waugh-Lovell / DML residualization
    W = rng.normal(size=n)
    X2 = 2.0 * W + rng.normal(size=n)
    Y2 = 3.0 * X2 + 4.0 * W + rng.normal(size=n)
    naive2 = np.cov(X2, Y2)[0, 1] / np.var(X2)
    x_res = X2 - np.polyval(np.polyfit(W, X2, 1), W)
    y_res = Y2 - np.polyval(np.polyfit(W, Y2, 1), W)
    dml_est = float((x_res @ y_res) / (x_res @ x_res))
    print(f"Naive={naive2:.3f} (theory 4.6), DML residualized={dml_est:.3f} (true 3.0)")
    assert abs(naive2 - 4.6) < 0.1 and abs(dml_est - 3.0) < 0.05
    print("Ch05 verification passed!")


if __name__ == "__main__":
    main()
