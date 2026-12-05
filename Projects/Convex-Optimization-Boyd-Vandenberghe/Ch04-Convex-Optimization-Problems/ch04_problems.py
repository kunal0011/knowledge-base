"""Boyd Ch 4 Lab: Optimality Criterion & Projected Gradient Verification."""
import numpy as np


def verify_ch04() -> None:
    # Projected gradient descent on x >= 0 for f(x) = 0.5*((x1-2)^2 + (x2+1)^2)
    x = np.array([5.0, 5.0])
    for _ in range(50):
        grad = np.array([x[0] - 2.0, x[1] + 1.0])
        x = np.maximum(0.0, x - 0.5 * grad)
    assert np.allclose(x, [2.0, 0.0])
    print("[PASS] Boyd Ch 4: Constrained Optimality Criterion verified")


if __name__ == "__main__":
    verify_ch04()
