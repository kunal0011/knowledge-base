"""Wasserman Ch 11 Lab: Beta-Binomial & Normal-Normal Conjugate Posteriors."""
import numpy as np


def verify_ch11() -> None:
    # Type 1: Beta(7, 3) mean = 0.7
    rng = np.random.default_rng(111)
    p_post = rng.beta(7.0, 3.0, size=100000)
    assert np.isclose(np.mean(p_post), 0.7, atol=0.005)

    # Type 2: Normal-Normal
    tau_n2 = 1.0 / (1.0 / 4.0 + 8.0 / 2.0)
    mu_n = tau_n2 * (0.0 + (8.0 / 2.0) * 3.0)
    assert np.isclose(tau_n2, 4.0 / 17.0)
    assert np.isclose(mu_n, 48.0 / 17.0)
    print(f"[PASS] Wasserman Ch 11: Beta-Binomial & Normal-Normal (mu_n={mu_n:.4f}) verified")


if __name__ == "__main__":
    verify_ch11()
