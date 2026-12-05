"""Pearl Ch 2 Lab: Collider Bias (Berkson's Paradox) & M-Bias Verification."""
import numpy as np


def main() -> None:
    # Numerical 2: Exact Berkson's Paradox
    rng = np.random.default_rng(7)
    n = 200000
    T = rng.integers(0, 2, size=n)
    A = rng.integers(0, 2, size=n)
    S = ((T + A) >= 1).astype(int)

    cov_marginal = np.cov(T, A)[0, 1]
    mask = S == 1
    cov_cond = np.cov(T[mask], A[mask])[0, 1]
    print(f"Marginal Cov(T,A)={cov_marginal:.4f}, Cond Cov(T,A|S=1)={cov_cond:.4f} (exact {-1/9:.4f})")
    assert abs(cov_marginal) < 0.01
    assert np.isclose(cov_cond, -1.0 / 9.0, atol=0.01)

    # Numerical 1: M-bias path X <- Z1 -> Z2 <- Z3 -> Y
    Z1 = rng.normal(size=n)
    Z3 = rng.normal(size=n)
    Z2 = Z1 + Z3 + 0.2 * rng.normal(size=n)
    X = Z1 + 0.2 * rng.normal(size=n)
    Y = Z3 + 0.2 * rng.normal(size=n)  # True causal effect of X on Y is 0!
    # Unadjusted correlation is ~0, but conditioning on Z2 alone induces spurious correlation!
    corr_raw = np.corrcoef(X, Y)[0, 1]
    # Regress X and Y on Z2
    res_x = X - np.polyval(np.polyfit(Z2, X, 1), Z2)
    res_y = Y - np.polyval(np.polyfit(Z2, Y, 1), Z2)
    corr_cond_z2 = np.corrcoef(res_x, res_y)[0, 1]
    print(f"M-bias raw corr={corr_raw:.4f}, corr|Z2={corr_cond_z2:.4f} (spurious!)")
    assert abs(corr_raw) < 0.02 and corr_cond_z2 < -0.3
    print("Ch02 verification passed!")


if __name__ == "__main__":
    main()
