"""Cover & Thomas Ch 9-10 Lab: Water-Filling & Rate-Distortion."""
import numpy as np


def verify_ch09_10() -> None:
    noise = np.array([1.0, 2.0, 5.0])
    P_total = 4.0
    lo, hi = 0.0, 10.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if np.sum(np.maximum(0.0, mid - noise)) < P_total:
            lo = mid
        else:
            hi = mid
    nu = 0.5 * (lo + hi)
    P_opt = np.maximum(0.0, nu - noise)
    assert np.allclose(P_opt, [2.5, 1.5, 0.0])
    cap = float(0.5 * np.sum(np.log2(1.0 + P_opt / noise)))
    assert np.isclose(cap, 1.3074, atol=1e-3)
    print(f"[PASS] Cover Ch 9-10: Water-filling P*={P_opt}, Capacity={cap:.4f} bits")


if __name__ == "__main__":
    verify_ch09_10()
