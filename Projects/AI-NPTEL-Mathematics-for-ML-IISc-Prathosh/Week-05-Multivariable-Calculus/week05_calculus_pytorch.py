#!/usr/bin/env python3
"""Week 05 PyTorch Lab: Autograd Jacobians, Hessians & Softmax Jacobian."""
import torch
import torch.nn.functional as F


def run_tests() -> None:
    def f(x):
        return x[0] ** 2 * x[1] + 3.0 * x[1]

    x0 = torch.tensor([1.0, 2.0], dtype=torch.float64)
    g = torch.autograd.functional.jacobian(f, x0)
    assert torch.allclose(g, torch.tensor([4.0, 4.0], dtype=torch.float64), atol=1e-9)

    J_soft = torch.autograd.functional.jacobian(lambda z: F.softmax(z, dim=0), torch.tensor([0.0, 0.0], dtype=torch.float64))
    assert torch.allclose(J_soft, torch.tensor([[0.25, -0.25], [-0.25, 0.25]], dtype=torch.float64), atol=1e-9)
    print("Math Week 05 Multivariable Calculus PyTorch Lab: ALL PASSED!")


if __name__ == "__main__":
    run_tests()
