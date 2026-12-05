"""Stat 110 Ch 9 Lab: Adam's Law, Eve's Law & Hierarchical Models."""
import numpy as np


def verify_ch09() -> None:
    rng = np.random.default_rng(99)
    # Type 1: Compound Poisson S = sum_{i=1}^N X_i
    n_trials = 100000
    N = rng.poisson(10.0, size=n_trials)
    S = np.array([rng.exponential(5.0, size=n).sum() if n > 0 else 0.0 for n in N])
    assert np.isclose(np.mean(S), 50.0, atol=0.5)
    assert np.isclose(np.var(S), 500.0, rtol=0.05)

    # Type 3: Y | X ~ Unif(0, X), X ~ Unif(0, 1)
    x = rng.uniform(0.0, 1.0, size=200000)
    y = rng.uniform(0.0, x)
    assert np.isclose(np.mean(y), 0.25, atol=0.005)
    assert np.isclose(np.var(y), 7.0 / 144.0, atol=0.002)
    print(f"[PASS] Stat 110 Ch 9: Adam's & Eve's Laws verified (E[S]={np.mean(S):.2f}, Var[S]={np.var(S):.1f})")


if __name__ == "__main__":
    verify_ch09()
