#!/usr/bin/env python3
"""Week 07 PyTorch Lab: L-Smooth Gradient Descent & Condition Number."""
import torch


def run_tests() -> None:
    # f(x, y) = 4x^2 + y^2 -> L=8, optimal eta=1/8=0.125
    x = torch.tensor([3.0, 4.0], dtype=torch.float64, requires_grad=True)
    eta = 1.0 / 8.0
    for _ in range(40):
        loss = 4.0 * x[0] ** 2 + x[1] ** 2
        g = torch.autograd.grad(loss, x)[0]
        with torch.no_grad():
            x -= eta * g
    assert torch.allclose(x, torch.zeros(2, dtype=torch.float64), atol=1e-4)
    print("Math Week 07 Convexity & L-Smooth GD PyTorch Lab: ALL PASSED!")


if __name__ == "__main__":
    run_tests()
