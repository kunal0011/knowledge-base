#!/usr/bin/env python3
"""Week 02 PyTorch Lab: Sigmoid Derivative & Exact ReLU XOR Network."""
import math
import torch
import torch.nn.functional as F


def run_tests() -> None:
    z = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    s = torch.sigmoid(z)
    s.backward()
    assert math.isclose(z.grad.item(), 0.25, abs_tol=1e-9)

    X = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=torch.float64)
    h1 = F.relu(X.sum(dim=1))
    h2 = F.relu(X.sum(dim=1) - 1.0)
    y = h1 - 2.0 * h2
    assert torch.equal(y, torch.tensor([0.0, 1.0, 1.0, 0.0], dtype=torch.float64))
    print("DL Week 02 Sigmoid & MLP PyTorch Lab: ALL PASSED!")


if __name__ == "__main__":
    run_tests()
