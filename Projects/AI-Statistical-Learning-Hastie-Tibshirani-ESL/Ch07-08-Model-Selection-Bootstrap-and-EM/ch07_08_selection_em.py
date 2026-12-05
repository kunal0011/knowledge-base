"""ESL Ch 7-8 Lab: Bagging Variance Reduction & Mallows Cp."""
import numpy as np


def verify_ch07_08() -> None:
    var_10 = 0.4 * 10.0 + ((1.0 - 0.4) / 10.0) * 10.0
    assert np.isclose(var_10, 4.6)
    cp_a = 1.80 + (2 * 5 / 100.0) * 2.0
    cp_b = 1.35 + (2 * 20 / 100.0) * 2.0
    assert cp_a < cp_b
    print(f"[PASS] ESL Ch 7-8: Bagging var(B=10)={var_10:.1f}, Cp(A)={cp_a:.2f} < Cp(B)={cp_b:.2f}")


if __name__ == "__main__":
    verify_ch07_08()
