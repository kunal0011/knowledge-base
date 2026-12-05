"""Sutton & Barto Ch 5-6 Lab: Batch TD vs MC & SARSA vs Q-Learning."""
import numpy as np


def verify_ch05_06() -> None:
    q_sarsa = 2.0 + 0.5 * (1.0 + 0.9 * 1.0 - 2.0)
    q_ql = 2.0 + 0.5 * (1.0 + 0.9 * 4.0 - 2.0)
    assert np.isclose(q_sarsa, 1.95) and np.isclose(q_ql, 3.30)
    print(f"[PASS] Sutton-Barto Ch 5-6: SARSA={q_sarsa:.2f}, Q-Learning={q_ql:.2f}")


if __name__ == "__main__":
    verify_ch05_06()
