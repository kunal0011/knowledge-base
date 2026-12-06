"""NPTEL DL Week 07 Lab: Conv2D Geometry, Receptive Field, & MaxPool Backprop."""
import numpy as np


def main() -> None:
    # Q1: Conv2D output size & params
    H_out = (64 + 2 * 1 - 3) // 2 + 1
    params = (3 * 3 * 3 + 1) * 32
    assert H_out == 32 and params == 896

    # Q2: Receptive field of 3x (3x3, S=1)
    r = 1
    for _ in range(3):
        r += (3 - 1) * 1
    assert r == 7

    # MaxPool backward routing check
    patch = np.array([[1.0, 5.0], [2.0, 3.0]])
    grad_out = 10.0
    grad_in = np.zeros_like(patch)
    idx = np.unravel_index(np.argmax(patch), patch.shape)
    grad_in[idx] = grad_out
    assert np.allclose(grad_in, [[0.0, 10.0], [0.0, 0.0]])
    print("Week 07 CNN Foundations verification passed!")


if __name__ == "__main__":
    main()
