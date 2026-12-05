"""ESL Ch 4 Lab: LDA Decision Boundary & IRLS Logistic Regression."""
import numpy as np


def verify_ch04() -> None:
    mu1, mu2 = np.array([0.0, 0.0]), np.array([2.0, 4.0])
    w = mu2 - mu1
    b = -0.5 * (mu2 @ mu2 - mu1 @ mu1)
    assert np.isclose(w @ np.array([1.0, 2.0]) + b, 0.0)
    print("[PASS] ESL Ch 4: LDA perpendicular bisector boundary verified")


if __name__ == "__main__":
    verify_ch04()
