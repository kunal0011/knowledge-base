"""Goodfellow Ch 19-20 Lab: Mean-Field Fixed-Point Iteration & Autoregressive Chain Rule."""
import numpy as np


def sigmoid(z: float) -> float:
    return float(1.0 / (1.0 + np.exp(-z)))


def main() -> None:
    # Numerical 1: Mean-Field Coordinate Ascent
    mu1, mu2 = 0.5, 0.8
    mu1_step1 = sigmoid(2.0 * mu2 - 0.5)
    mu2_step1 = sigmoid(2.0 * mu1_step1 - 0.5)
    print(f"Step 1: mu1={mu1_step1:.5f}, mu2={mu2_step1:.5f}")
    assert np.isclose(mu1_step1, 0.75026, atol=1e-4)

    for _ in range(50):
        mu1 = sigmoid(2.0 * mu2 - 0.5)
        mu2 = sigmoid(2.0 * mu1 - 0.5)
    print(f"Converged fixed point: mu1={mu1:.5f}, mu2={mu2:.5f}")
    assert np.isclose(mu1, mu2) and np.isclose(mu1, sigmoid(2.0 * mu1 - 0.5))

    # Numerical 2: Autoregressive exact probability
    p_x = 0.6 * 0.7 * 0.8
    print(f"Autoregressive p(x) = {p_x:.3f}, log p(x) = {np.log(p_x):.5f}")
    assert np.isclose(p_x, 0.336)
    print("Ch19-20 verification passed!")


if __name__ == "__main__":
    main()
