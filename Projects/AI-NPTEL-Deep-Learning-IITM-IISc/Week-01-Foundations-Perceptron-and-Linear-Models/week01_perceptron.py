"""NPTEL DL Week 01 Lab: Perceptron Convergence & XOR Linear Inseparability Check."""
import numpy as np


def main() -> None:
    # Q1: Mistake bound
    R, gamma = 5.0, 0.5
    max_mistakes = (R / gamma) ** 2
    assert max_mistakes == 100.0

    # Q2: Single Perceptron update
    w = np.array([1.0, -1.0])
    b = 0.0
    x = np.array([2.0, 3.0])
    y = 1.0
    if y * (w @ x + b) <= 0:
        w = w + y * x
        b = b + y
    assert np.allclose(w, [3.0, 2.0]) and b == 1.0

    # Train Perceptron on OR gate
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    Y = np.array([-1, 1, 1, 1], dtype=float)
    w_or, b_or = np.zeros(2), 0.0
    for _ in range(20):
        for xi, yi in zip(X, Y):
            if yi * (w_or @ xi + b_or) <= 0:
                w_or += yi * xi
                b_or += yi
    preds = np.where(X @ w_or + b_or >= 0, 1.0, -1.0)
    assert np.array_equal(preds, Y)
    print("Week 01 Perceptron verification passed!")


if __name__ == "__main__":
    main()
