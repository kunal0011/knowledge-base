#!/usr/bin/env python3
"""Week 07 PyTorch Lab: Semi-Gradient Linear TD(0) & Baird's Counterexample Demo."""
import torch


def run_tests() -> None:
    w = torch.tensor([1.0, 0.5], dtype=torch.float64)
    x1 = torch.tensor([1.0, 2.0], dtype=torch.float64)
    x2 = torch.tensor([2.0, 1.0], dtype=torch.float64)
    r, gamma, alpha = 3.0, 0.5, 0.1
    delta = r + gamma * (w @ x2) - (w @ x1)
    w_new = w + alpha * delta * x1
    assert torch.allclose(w_new, torch.tensor([1.225, 0.95], dtype=torch.float64), atol=1e-9)
    print("Week 07 Function Approximation PyTorch Lab: ALL PASSED!")


if __name__ == "__main__":
    run_tests()
