"""Goodfellow Ch 16-18 Lab: Energy-Based Partition Function & RBM Conditionals."""
import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def main() -> None:
    # Numerical 1: 2-Spin Energy Model exact Z & gradient
    J = 1.0
    states = np.array([[1, 1], [-1, -1], [1, -1], [-1, 1]], dtype=float)
    energies = -J * states[:, 0] * states[:, 1]
    unnorm = np.exp(-energies)
    Z = np.sum(unnorm)
    probs = unnorm / Z
    expected_x1x2 = np.sum(probs * (states[:, 0] * states[:, 1]))
    grad_log_p = 1.0 - expected_x1x2
    print(f"Z={Z:.5f}, p(+1,+1)={probs[0]:.5f}, d log p / dJ = {grad_log_p:.5f}")
    assert np.isclose(Z, 2 * np.e + 2 / np.e)
    assert np.isclose(grad_log_p, 1.0 - np.tanh(J))

    # Numerical 2: RBM hidden conditional probabilities
    v = np.array([1.0, 0.0])
    c = np.array([0.0, -0.5])
    W = np.array([[1.0, -1.0], [0.5, 2.0]])
    p_h = sigmoid(c + W.T @ v)
    print(f"RBM P(h=1|v) = {p_h.round(5)}")
    assert np.allclose(p_h, [0.73106, 0.18243], atol=1e-4)
    print("Ch16-18 verification passed!")


if __name__ == "__main__":
    main()
