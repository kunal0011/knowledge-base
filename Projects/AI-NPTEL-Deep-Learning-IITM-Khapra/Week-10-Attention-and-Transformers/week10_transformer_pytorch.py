#!/usr/bin/env python3
"""Week 10 PyTorch Lab: Scaled Dot-Product Causal Attention Verification."""
import math
import torch
import torch.nn.functional as F


def run_tests() -> None:
    Q = torch.tensor([[2.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0]], dtype=torch.float64)
    K = Q.clone()
    V = torch.tensor([[10.0, 0.0], [0.0, 20.0]], dtype=torch.float64)
    scores = (Q @ K.T) / math.sqrt(4.0)
    mask = torch.triu(torch.full((2, 2), float("-inf"), dtype=torch.float64), diagonal=1)
    out = F.softmax(scores + mask, dim=-1) @ V
    assert torch.allclose(out[0], torch.tensor([10.0, 0.0], dtype=torch.float64), atol=1e-9)
    p1 = 1.0 / (1.0 + math.exp(2.0))
    assert torch.allclose(out[1], torch.tensor([10.0 * p1, 20.0 * (1.0 - p1)], dtype=torch.float64), atol=1e-6)
    print("DL Week 10 Attention & Transformers PyTorch Lab: ALL PASSED!")


if __name__ == "__main__":
    run_tests()
