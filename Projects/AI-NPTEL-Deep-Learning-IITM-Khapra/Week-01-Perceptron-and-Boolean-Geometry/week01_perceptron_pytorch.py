#!/usr/bin/env python3
"""Week 01 PyTorch Lab: Perceptron Learning Algorithm & Linear Separability."""
import torch


def run_tests() -> None:
    w = torch.tensor([1.0, -1.0], dtype=torch.float64)
    b = torch.tensor(0.0, dtype=torch.float64)
    x = torch.tensor([2.0, 3.0], dtype=torch.float64)
    y = 1.0
    if y * (w @ x + b) <= 0:
        w = w + y * x
        b = b + y
    assert torch.allclose(w, torch.tensor([3.0, 2.0], dtype=torch.float64))
    assert b.item() == 1.0
    print("DL Week 01 Perceptron PyTorch Lab: ALL PASSED!")


if __name__ == "__main__":
    run_tests()
