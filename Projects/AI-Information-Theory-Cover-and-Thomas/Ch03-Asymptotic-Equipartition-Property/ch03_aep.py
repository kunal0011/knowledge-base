"""Cover & Thomas Ch 3 Lab: AEP Convergence of -1/n log2 p(X^n) -> H(X)."""
import numpy as np


def verify_ch03() -> None:
    rng = np.random.default_rng(30)
    p = 0.1
    H = -p * np.log2(p) - (1 - p) * np.log2(1 - p)
    n = 5000
    x = rng.binomial(1, p, size=(3000, n))
    log_probs = -(x * np.log2(p) + (1 - x) * np.log2(1 - p)).mean(axis=1)
    assert np.isclose(np.mean(log_probs), H, atol=0.005)
    assert np.mean(np.abs(log_probs - H) < 0.05) > 0.99
    print(f"[PASS] Cover Ch 3: AEP verified (-1/n log p -> H={H:.4f} bits)")


if __name__ == "__main__":
    verify_ch03()
