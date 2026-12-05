"""Raschka Ch 8 Lab: Self-Consistency Boost, GRPO Clipped Objective, & DSA Ratio."""
import math
import numpy as np


def main() -> None:
    # Numerical 1: Binomial Self-Consistency (N=5, p=0.60)
    p, N = 0.60, 5
    p_maj = sum(math.comb(N, k) * (p**k) * ((1 - p) ** (N - k)) for k in range(3, N + 1))
    print(f"Single-pass p={p:.2f} -> Majority-of-5 p={p_maj:.5f}")
    assert np.isclose(p_maj, 0.68256)

    # Numerical 2: GRPO Advantages & Clipped Objective
    rewards = np.array([1.0, 0.0, 0.0, 1.0])
    adv = (rewards - rewards.mean()) / rewards.std()
    rho1, eps = 1.35, 0.2
    surr1 = rho1 * adv[0]
    surr2 = np.clip(rho1, 1.0 - eps, 1.0 + eps) * adv[0]
    obj1 = min(surr1, surr2)
    print(f"GRPO adv={adv}, clipped objective[0]={obj1:.2f}")
    assert np.allclose(adv, [1.0, -1.0, -1.0, 1.0]) and np.isclose(obj1, 1.20)

    # Numerical 3: DSA 128k -> top-2048 speedup
    speedup = 131072 / 2048
    print(f"DSA attention pair reduction = {speedup:.0f}x")
    assert speedup == 64.0
    print("Ch08 Reasoning & Architecture verification passed!")


if __name__ == "__main__":
    main()
