"""Goodfellow Ch 9-10 Lab: 1D Cross-Correlation, RNN Gradient Decay, LSTM Step."""
import numpy as np


def main() -> None:
    # Numerical 1: 1D Cross-Correlation (valid & same)
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    k = np.array([1.0, 0.0, -1.0])
    valid = np.correlate(x, k, mode="valid")
    same = np.correlate(x, k, mode="same")
    print(f"valid = {valid}, same = {same}")
    assert np.allclose(valid, [-2.0, -2.0, -2.0])
    assert np.allclose(same, [-2.0, -2.0, -2.0, -2.0, 4.0])

    # Numerical 2: RNN exponential decay/explosion
    print(f"0.8^20 = {0.8**20:.5f}, 1.25^20 = {1.25**20:.3f}")
    assert np.isclose(0.8**20, 0.011529, atol=1e-5)

    # Numerical 3: LSTM cell step
    c0, c_tilde = 2.0, 0.5
    f, g, q = 0.9, 0.2, 0.8
    c1 = f * c0 + g * c_tilde
    h1 = q * np.tanh(c1)
    print(f"LSTM c1 = {c1:.4f}, h1 = {h1:.5f}")
    assert np.isclose(c1, 1.9) and np.isclose(h1, 0.76499, atol=1e-4)
    print("Ch09-10 verification passed!")


if __name__ == "__main__":
    main()
