"""Sutton & Barto Ch 7-8 Lab: n-Step Return Targets."""
import numpy as np


def verify_ch07_08() -> None:
    g_1 = 2.0 + 0.5 * 10.0
    g_3 = 2.0 + 0.5 * 0.0 + 0.25 * 4.0 + 0.125 * 8.0
    assert np.isclose(g_1, 7.0) and np.isclose(g_3, 4.0)
    print(f"[PASS] Sutton-Barto Ch 7-8: G_0:1={g_1:.1f}, G_0:3={g_3:.1f} verified")


if __name__ == "__main__":
    verify_ch07_08()
