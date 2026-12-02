#!/usr/bin/env python3
"""Week 05 PyTorch Lab: TD(0), SARSA, Q-Learning & Expected SARSA."""
import math
import torch


def run_tests() -> None:
    alpha, gamma = 0.2, 0.9
    q_s1_a1 = 10.0
    q_s2 = torch.tensor([12.0, 4.0], dtype=torch.float64)
    r = 5.0

    # SARSA (A_{t+1} = 1 -> Q=4.0)
    sarsa = q_s1_a1 + alpha * (r + gamma * q_s2[1].item() - q_s1_a1)
    assert math.isclose(sarsa, 9.72, abs_tol=1e-9)

    # Q-Learning
    ql = q_s1_a1 + alpha * (r + gamma * q_s2.max().item() - q_s1_a1)
    assert math.isclose(ql, 11.16, abs_tol=1e-9)

    # Expected SARSA
    pi_s2 = torch.tensor([0.9, 0.1], dtype=torch.float64)
    exp_sarsa = q_s1_a1 + alpha * (r + gamma * (pi_s2 @ q_s2).item() - q_s1_a1)
    assert math.isclose(exp_sarsa, 11.016, abs_tol=1e-9)
    print("Week 05 TD Learning (SARSA / Q-Learning / Expected SARSA) PyTorch Lab: ALL PASSED!")


if __name__ == "__main__":
    run_tests()
