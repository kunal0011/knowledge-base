#!/usr/bin/env python3
"""Week 07 PyTorch Lab: Kaiming Init & RMSNorm Verification."""
import math
import torch
import torch.nn as nn


def rms_norm(x: torch.Tensor, gamma: torch.Tensor, eps: float = 0.0) -> torch.Tensor:
    rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x / rms) * gamma


def run_tests() -> None:
    x = torch.tensor([[3.0, 4.0]], dtype=torch.float64)
    out = rms_norm(x, torch.ones(2, dtype=torch.float64))
    assert math.isclose(out[0, 0].item(), 3.0 / math.sqrt(12.5), abs_tol=1e-9)
    assert math.isclose(out[0, 1].item(), 4.0 / math.sqrt(12.5), abs_tol=1e-9)

    layer = nn.Linear(512, 256, bias=False)
    nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
    assert math.isclose(layer.weight.std().item(), 1.0 / 16.0, abs_tol=0.01)
    print("DL Week 07 Normalization & Init PyTorch Lab: ALL PASSED!")


if __name__ == "__main__":
    run_tests()
