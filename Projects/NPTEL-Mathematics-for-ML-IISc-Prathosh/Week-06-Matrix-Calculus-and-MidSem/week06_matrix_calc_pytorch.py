#!/usr/bin/env python3
"""Week 06 PyTorch Lab: Matrix Calculus & Quadratic Form Gradients."""
import torch


def run_tests() -> None:
    A = torch.tensor([[3.0, 1.0], [1.0, 2.0]], dtype=torch.float64)
    w = torch.tensor([1.0, 2.0], dtype=torch.float64, requires_grad=True)
    loss = w @ A @ w
    loss.backward()
    assert torch.allclose(w.grad, torch.tensor([10.0, 10.0], dtype=torch.float64), atol=1e-9)
    print("Math Week 06 Matrix Calculus PyTorch Lab: ALL PASSED!")


if __name__ == "__main__":
    run_tests()
