#!/usr/bin/env python3
"""Week 06 PyTorch Lab: n-Step Returns, TD(lambda) & Eligibility Traces."""
import math
import torch


def lambda_return_t0(rewards: list[float], values: list[float], gamma: float, lam: float) -> float:
    T = len(rewards)
    g_lam = 0.0
    for n in range(1, T):
        g_n = sum((gamma ** k) * rewards[k] for k in range(n)) + (gamma ** n) * values[n]
        g_lam += (1.0 - lam) * (lam ** (n - 1)) * g_n
    g_mc = sum((gamma ** k) * rewards[k] for k in range(T))
    g_lam += (lam ** (T - 1)) * g_mc
    return g_lam


def run_tests() -> None:
    # Lecture Numerical: r=[2, 6], V=[1, 4], gamma=0.5, lam=0.4 -> 4.4
    assert math.isclose(lambda_return_t0([2.0, 6.0], [1.0, 4.0], 0.5, 0.4), 4.4, abs_tol=1e-9)

    # Mid-Sem Q6: Accumulating trace E_2(s0) for [s0, s1, s0] with gamma=0.8, lam=0.5
    e = torch.zeros(2, dtype=torch.float64)
    for s in [0, 1, 0]:
        e *= 0.8 * 0.5
        e[s] += 1.0
    assert math.isclose(e[0].item(), 1.16, abs_tol=1e-9)
    print("Week 06 TD(lambda) & Mid-Sem Verification PyTorch Lab: ALL PASSED!")


if __name__ == "__main__":
    run_tests()
