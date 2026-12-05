#!/usr/bin/env python3
"""Week 05 PyTorch Lab: Inverted Dropout & Label Smoothing Verification."""
import math
import torch
import torch.nn.functional as F


def run_tests() -> None:
    # Verify Inverted Dropout scaling (p=0.2 -> scale 1/0.8 = 1.25)
    h = torch.tensor([4.0, 2.0, 5.0], dtype=torch.float64)
    mask = torch.tensor([1.0, 0.0, 1.0], dtype=torch.float64)
    h_drop = (h * mask) / (1.0 - 0.2)
    assert torch.allclose(h_drop, torch.tensor([5.0, 0.0, 6.25], dtype=torch.float64))

    # Label Smoothing Cross-Entropy (eps=0.1, K=5)
    logits = torch.zeros((1, 5), dtype=torch.float64)  # uniform log(5)
    loss = F.cross_entropy(logits, torch.tensor([0]), label_smoothing=0.1)
    assert math.isclose(loss.item(), math.log(5.0), abs_tol=1e-9)
    print("DL Week 05 Regularization PyTorch Lab: ALL PASSED!")


if __name__ == "__main__":
    run_tests()
