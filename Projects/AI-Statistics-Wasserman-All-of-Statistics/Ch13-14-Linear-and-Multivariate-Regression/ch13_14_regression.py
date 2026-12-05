"""Wasserman Ch 13-14 Lab: OLS Hat Matrix & Exact LOOCV Shortcut Verification."""
import numpy as np


def verify_ch13_14() -> None:
    X = np.array([[1.0, 1.0], [1.0, 2.0], [1.0, 3.0]])
    Y = np.array([2.0, 3.0, 7.0])
    H = X @ np.linalg.inv(X.T @ X) @ X.T
    y_hat = H @ Y
    loocv_shortcut = np.mean(((Y - y_hat) / (1.0 - np.diag(H))) ** 2)

    # Brute-force 3-fold LOOCV
    errs = []
    for i in range(3):
        mask = np.arange(3) != i
        b_i = np.linalg.lstsq(X[mask], Y[mask], rcond=None)[0]
        errs.append((Y[i] - X[i] @ b_i) ** 2)
    assert np.isclose(loocv_shortcut, np.mean(errs))
    assert np.isclose(loocv_shortcut, 6.75)
    print(f"[PASS] Wasserman Ch 13-14: Hat-matrix LOOCV shortcut={loocv_shortcut:.2f} matches brute-force")


if __name__ == "__main__":
    verify_ch13_14()
