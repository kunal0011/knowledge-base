"""Goodfellow Ch 6-8 Lab: XOR ReLU Network, L1 vs L2 Shrinkage, FGSM Amplification."""
import numpy as np


def main() -> None:
    # Numerical 1: Exact XOR ReLU Network
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    W = np.array([[1.0, 1.0], [1.0, 1.0]])
    c = np.array([0.0, -1.0])
    w_out = np.array([1.0, -2.0])
    h = np.maximum(0.0, X @ W.T + c)
    y = h @ w_out
    print(f"XOR outputs = {y}")
    assert np.allclose(y, [0.0, 1.0, 1.0, 0.0])

    # Numerical 2: L2 vs L1 Shrinkage
    w_star = np.array([2.0, 0.2])
    H_diag = np.array([10.0, 1.0])
    alpha = 1.0
    w_l2 = (H_diag / (H_diag + alpha)) * w_star
    w_l1 = np.sign(w_star) * np.maximum(np.abs(w_star) - alpha / H_diag, 0.0)
    print(f"w_L2 = {w_l2.round(4)}, w_L1 = {w_l1.round(4)}")
    assert np.isclose(w_l1[1], 0.0) and w_l2[1] > 0.0

    # Numerical 3: FGSM High-Dim Perturbation
    w = np.full(1000, 0.1)
    eta = 0.01 * np.sign(w)
    shift = float(w @ eta)
    print(f"FGSM activation shift (d=1000, eps=0.01) = {shift:.2f}")
    assert np.isclose(shift, 1.0)
    print("Ch06-08 verification passed!")


if __name__ == "__main__":
    main()
