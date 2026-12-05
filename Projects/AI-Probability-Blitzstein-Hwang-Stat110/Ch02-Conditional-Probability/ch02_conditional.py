"""Stat 110 Ch 2 Lab: Bayes Updating, Monty Hall Simulation & First-Step Recursion."""
import numpy as np


def verify_ch02() -> None:
    # Type 1 & 2: Bayes disease testing
    p_d = 0.01
    p_pos_d, p_pos_dc = 0.95, 0.05
    p1 = (p_pos_d * p_d) / (p_pos_d * p_d + p_pos_dc * (1 - p_d))
    assert np.isclose(p1, 19 / 118)
    p2 = (p_pos_d * p1) / (p_pos_d * p1 + p_pos_dc * (1 - p1))
    assert np.isclose(p2, 361 / 460)

    # Monty Hall Monte Carlo
    rng = np.random.default_rng(110)
    n = 100000
    car = rng.integers(0, 3, size=n)
    pick = rng.integers(0, 3, size=n)
    win_switch = np.mean(car != pick)
    assert np.isclose(win_switch, 2.0 / 3.0, atol=0.01)
    print(f"[PASS] Stat 110 Ch 2: Bayes=({p1:.4f}, {p2:.4f}), Monty Hall switch={win_switch:.4f}")


if __name__ == "__main__":
    verify_ch02()
