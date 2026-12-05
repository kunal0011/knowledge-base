"""Sutton & Barto Ch 12-13 Lab: Softmax Policy Gradient & Zero-Bias Baseline."""
import numpy as np


def verify_ch12_13() -> None:
    pi = np.array([0.7, 0.3])
    grad_log_pi_a1 = np.array([1.0, 0.0]) - pi
    assert np.allclose(grad_log_pi_a1, [0.3, -0.3])
    # Baseline check: sum_a pi(a) * b * grad_log_pi(a) == 0
    grad_log_pi_a2 = np.array([0.0, 1.0]) - pi
    expected_baseline_term = pi[0] * 5.0 * grad_log_pi_a1 + pi[1] * 5.0 * grad_log_pi_a2
    assert np.allclose(expected_baseline_term, 0.0)
    print("[PASS] Sutton-Barto Ch 12-13: Policy Gradient & Zero-Bias Baseline verified")


if __name__ == "__main__":
    verify_ch12_13()
