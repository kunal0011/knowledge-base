"""NPTEL DL Week 02 Lab: Activations, Parameter Counting & XOR MLP."""
import numpy as np


def main() -> None:
    # Q1: Sigmoid max derivative
    z = np.linspace(-5, 5, 1001)
    sig = 1.0 / (1.0 + np.exp(-z))
    dsig = sig * (1.0 - sig)
    assert np.isclose(np.max(dsig), 0.25)

    # Q2: Parameter count
    params = (10 * 20 + 20) + (20 * 15 + 15) + (15 * 4 + 4)
    assert params == 599
    print("Week 02 MLP & Activations verification passed!")


if __name__ == "__main__":
    main()
