#!/usr/bin/env python3
"""Week 03 PyTorch Lab: Softmax Cross-Entropy & Manual Backprop Verification."""
import torch
import torch.nn.functional as F


def run_tests() -> None:
    logits = torch.tensor([[2.0, 0.0]], dtype=torch.float64, requires_grad=True)
    target = torch.tensor([0], dtype=torch.long)
    loss = F.cross_entropy(logits, target)
    loss.backward()
    probs = F.softmax(logits.detach(), dim=-1)
    expected_grad = probs - torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    assert torch.allclose(logits.grad, expected_grad, atol=1e-9)
    print("DL Week 03 Backpropagation PyTorch Lab: ALL PASSED!")


if __name__ == "__main__":
    run_tests()
