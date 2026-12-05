"""Cover & Thomas Ch 7 Lab: BSC, BEC & Symmetric Channel Capacity."""
import numpy as np


def verify_ch07() -> None:
    H2 = lambda p: float(-p * np.log2(p) - (1 - p) * np.log2(1 - p))
    c_bsc = 1.0 - H2(0.11)
    assert np.isclose(c_bsc, 0.5001, atol=1e-3)

    # Symmetric 3x3 channel capacity
    c_sym = np.log2(3.0) - 1.5
    assert np.isclose(c_sym, 0.08496, atol=1e-4)
    print(f"[PASS] Cover Ch 7: C_BSC(0.11)={c_bsc:.4f}, C_sym={c_sym:.4f} bits/use")


if __name__ == "__main__":
    verify_ch07()
