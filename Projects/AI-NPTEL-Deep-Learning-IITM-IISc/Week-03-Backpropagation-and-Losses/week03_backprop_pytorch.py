"""NPTEL DL Week 03 Lab: Matrix Backprop & Finite-Difference Gradient Check."""
import numpy as np


def main() -> None:
    # Q1: Dense Layer Backward Pass
    grad_a = np.array([2.0, -1.0])
    h_prev = np.array([3.0, 4.0])
    grad_W = np.outer(grad_a, h_prev)
    assert np.allclose(grad_W, [[6.0, 8.0], [-3.0, -4.0]])

    # Numerical gradient check on Softmax + Cross-Entropy
    a = np.array([1.2, -0.4, 0.8])
    y = np.array([0.0, 0.0, 1.0])

    def ce_loss(logits):
        ex = np.exp(logits - np.max(logits))
        p = ex / np.sum(ex)
        return float(-np.sum(y * np.log(p))), p

    loss, p = ce_loss(a)
    analytic = p - y
    eps = 1e-6
    fd = np.zeros_like(a)
    for i in range(len(a)):
        ap, am = a.copy(), a.copy()
        ap[i] += eps
        am[i] -= eps
        fd[i] = (ce_loss(ap)[0] - ce_loss(am)[0]) / (2 * eps)
    assert np.allclose(analytic, fd, atol=1e-6)
    print(f"Week 03 Backprop verified! CE={loss:.4f}, grad={analytic.round(4)}")


if __name__ == "__main__":
    main()
