"""Pearl Ch 3 Lab: Backdoor Adjustment, IPW, AIPW (Doubly Robust), and Frontdoor."""
import numpy as np


def main() -> None:
    # Numerical 1: Backdoor Adjustment & ATE
    pz = np.array([0.6, 0.4])
    ey_x1 = np.array([4.0, 10.0])
    ey_x0 = np.array([2.0, 6.0])
    ate = float(np.sum(pz * ey_x1) - np.sum(pz * ey_x0))
    print(f"Backdoor ATE = {ate:.2f}")
    assert np.isclose(ate, 2.8)

    # AIPW Double Robustness simulation: wrong outcome model OR wrong propensity still recovers ATE
    rng = np.random.default_rng(7)
    n = 40000
    Z = rng.normal(size=n)
    e_true = 1.0 / (1.0 + np.exp(-0.8 * Z))
    X = rng.binomial(1, e_true)
    mu0_true = 2.0 + 1.5 * Z
    mu1_true = mu0_true + 3.0  # True ATE = 3.0
    Y = np.where(X == 1, mu1_true, mu0_true) + rng.normal(scale=0.5, size=n)

    # Case A: Wrong propensity (constant 0.5), exact outcome model
    e_wrong = np.full(n, 0.5)
    aipw_a = np.mean(
        mu1_true - mu0_true + X * (Y - mu1_true) / e_wrong - (1 - X) * (Y - mu0_true) / (1 - e_wrong)
    )
    # Case B: Wrong outcome model (zeros), exact propensity
    mu_wrong = np.zeros(n)
    aipw_b = np.mean(
        mu_wrong - mu_wrong + X * (Y - mu_wrong) / e_true - (1 - X) * (Y - mu_wrong) / (1 - e_true)
    )
    print(f"AIPW (wrong e)={aipw_a:.3f}, AIPW (wrong mu)={aipw_b:.3f} (true 3.0)")
    assert abs(aipw_a - 3.0) < 0.05 and abs(aipw_b - 3.0) < 0.1

    # Numerical 2: Frontdoor Adjustment
    px = np.array([0.5, 0.5])
    py_m1 = np.array([0.6, 0.9])
    py_m0 = np.array([0.1, 0.5])
    p_do_m1 = float(np.sum(px * py_m1))
    p_do_m0 = float(np.sum(px * py_m0))

    p_do_x1 = 0.8 * p_do_m1 + 0.2 * p_do_m0
    p_do_x0 = 0.1 * p_do_m1 + 0.9 * p_do_m0
    frontdoor_ate = p_do_x1 - p_do_x0
    print(f"Frontdoor P(Y|do(X=1))={p_do_x1:.3f}, P(Y|do(X=0))={p_do_x0:.3f}, ATE={frontdoor_ate:.3f}")
    assert np.isclose(frontdoor_ate, 0.315)
    print("Ch03 verification passed!")


if __name__ == "__main__":
    main()
