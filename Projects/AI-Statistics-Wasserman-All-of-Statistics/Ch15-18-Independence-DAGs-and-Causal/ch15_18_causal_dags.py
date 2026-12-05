"""Wasserman Ch 15-18 Lab: Chi-Square Independence & Back-Door Causal Adjustment."""
import numpy as np


def verify_ch15_18() -> None:
    obs = np.array([[30.0, 10.0], [20.0, 40.0]])
    exp = np.outer(obs.sum(axis=1), obs.sum(axis=0)) / obs.sum()
    chi2 = np.sum((obs - exp) ** 2 / exp)
    assert np.isclose(chi2, 50.0 / 3.0)

    # Back-door ATE = 0.10 vs naive 0.42
    ey1 = 0.5 * 0.9 + 0.5 * 0.5
    ey0 = 0.5 * 0.8 + 0.5 * 0.4
    assert np.isclose(ey1 - ey0, 0.10)
    print(f"[PASS] Wasserman Ch 15-18: Chi2={chi2:.3f}, Causal ATE={ey1 - ey0:.2f}")


if __name__ == "__main__":
    verify_ch15_18()
