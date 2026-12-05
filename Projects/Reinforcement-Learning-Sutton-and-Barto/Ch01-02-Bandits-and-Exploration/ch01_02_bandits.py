"""Sutton & Barto Ch 1-2 Lab: Incremental Update & UCB Bandit."""
import math
import numpy as np


def verify_ch01_02() -> None:
    rewards = [2.0, 4.0, 6.0, 8.0]
    Q = 0.0
    for n, r in enumerate(rewards, start=1):
        Q = Q + (r - Q) / n
    assert np.isclose(Q, np.mean(rewards))

    ucb1 = 1.5 + 2.0 * math.sqrt(math.log(10.0) / 8.0)
    ucb2 = 1.0 + 2.0 * math.sqrt(math.log(10.0) / 2.0)
    assert ucb2 > ucb1
    print(f"[PASS] Sutton-Barto Ch 1-2: Incremental Q={Q:.1f}, UCB2={ucb2:.3f} > UCB1={ucb1:.3f}")


if __name__ == "__main__":
    verify_ch01_02()
