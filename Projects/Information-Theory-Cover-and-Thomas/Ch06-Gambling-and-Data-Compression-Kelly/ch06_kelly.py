"""Cover & Thomas Ch 6 Lab: Kelly Criterion Doubling Rate Simulation."""
import numpy as np


def verify_ch06() -> None:
    p = np.array([0.75, 0.25])
    o = np.array([2.0, 2.0])
    w_star = float(np.sum(p * np.log2(p * o)))
    assert np.isclose(w_star, 1.0 - (-0.75 * np.log2(0.75) - 0.25 * np.log2(0.25)))

    # Kelly beats suboptimal bet b=[0.9, 0.1] in long-run log-wealth
    b_sub = np.array([0.9, 0.1])
    w_sub = float(np.sum(p * np.log2(b_sub * o)))
    assert w_star > w_sub
    print(f"[PASS] Cover Ch 6: Kelly W*={w_star:.4f} > suboptimal W={w_sub:.4f} bits/race")


if __name__ == "__main__":
    verify_ch06()
