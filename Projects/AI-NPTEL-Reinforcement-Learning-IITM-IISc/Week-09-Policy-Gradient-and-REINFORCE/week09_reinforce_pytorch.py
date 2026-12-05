#!/usr/bin/env python3
"""Week 09 PyTorch Lab: REINFORCE with Baseline via Autograd."""
import torch
import torch.nn.functional as F


def run_tests() -> None:
    theta = torch.tensor([0.0, 0.0], dtype=torch.float64, requires_grad=True)
    log_probs = F.log_softmax(theta, dim=0)
    adv = 6.0
    loss = -(log_probs[0] * adv)  # minimize negative objective
    loss.backward()
    with torch.no_grad():
        theta_new = theta - 0.1 * theta.grad
    assert torch.allclose(theta_new, torch.tensor([0.3, -0.3], dtype=torch.float64), atol=1e-9)
    print("Week 09 Policy Gradient & REINFORCE PyTorch Lab: ALL PASSED!")


if __name__ == "__main__":
    run_tests()
