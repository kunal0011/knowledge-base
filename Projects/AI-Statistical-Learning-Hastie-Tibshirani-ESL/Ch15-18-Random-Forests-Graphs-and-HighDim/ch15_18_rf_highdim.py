"""ESL Ch 15-18 Lab: OOB Bootstrap Fraction & Precision Matrix Independence."""
import numpy as np


def verify_ch15_18() -> None:
    n = 1000
    oob_frac = (1.0 - 1.0 / n) ** n
    assert np.isclose(oob_frac, np.exp(-1.0), atol=1e-3)

    Theta = np.array([[2.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 2.0]])
    Sigma = np.linalg.inv(Theta)
    # Note: Sigma[0, 2] > 0 (marginally correlated), even though Theta[0, 2] == 0 (cond indep)!
    assert Sigma[0, 2] > 0 and np.isclose(Theta[0, 2], 0.0)
    print(f"[PASS] ESL Ch 15-18: OOB={oob_frac:.4f}, Sigma_13={Sigma[0,2]:.2f} > 0 while Theta_13=0")


if __name__ == "__main__":
    verify_ch15_18()
