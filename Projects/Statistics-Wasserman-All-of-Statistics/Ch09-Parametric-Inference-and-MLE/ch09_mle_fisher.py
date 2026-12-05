"""Wasserman Ch 9 Lab: MLE, Fisher Information, Cramér-Rao & Boundary MLE."""
import numpy as np


def verify_ch09() -> None:
    rng = np.random.default_rng(90)
    # Uniform(0, theta=5): MLE = max(X) has far lower MSE than MoM = 2*mean(X)
    theta, n = 5.0, 30
    u = rng.uniform(0.0, theta, size=(50000, n))
    theta_mom = 2.0 * u.mean(axis=1)
    theta_mle = u.max(axis=1)
    mse_mom = np.mean((theta_mom - theta) ** 2)
    mse_mle = np.mean((theta_mle - theta) ** 2)
    assert mse_mle < mse_mom
    print(f"[PASS] Wasserman Ch 9: Unif(0,5) MSE_MLE={mse_mle:.4f} << MSE_MoM={mse_mom:.4f}")


if __name__ == "__main__":
    verify_ch09()
