"""Boyd Ch 5 Lab: Strong Duality & KKT Verification."""
import numpy as np


def verify_ch05() -> None:
    # Type 1: min x1^2 + x2^2 s.t. x1 + x2 >= 4
    lam_star = 4.0
    x_star = np.array([lam_star / 2.0, lam_star / 2.0])
    p_star = float(np.sum(x_star**2))
    d_star = 4.0 * lam_star - 0.5 * (lam_star**2)
    assert np.isclose(p_star, d_star) and np.isclose(p_star, 8.0)
    print(f"[PASS] Boyd Ch 5: Strong Duality verified (p*={p_star:.1f} == d*={d_star:.1f})")


if __name__ == "__main__":
    verify_ch05()
