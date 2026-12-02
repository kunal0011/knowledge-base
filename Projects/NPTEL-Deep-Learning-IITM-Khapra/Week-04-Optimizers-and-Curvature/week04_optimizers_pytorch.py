#!/usr/bin/env python3
"""Week 04 PyTorch Lab: Adam Bias Correction & Momentum Verification."""
import math
import torch


def run_tests() -> None:
    theta = torch.tensor([1.0], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([theta], lr=0.1, betas=(0.9, 0.999), eps=1e-8)
    # Loss = 2 * theta -> grad = 2.0
    loss = 2.0 * theta
    loss.backward()
    opt.step()
    assert math.isclose(theta.item(), 0.90, abs_tol=1e-6)
    print("DL Week 04 Optimizers (Adam) PyTorch Lab: ALL PASSED!")


if __name__ == "__main__":
    run_tests()
