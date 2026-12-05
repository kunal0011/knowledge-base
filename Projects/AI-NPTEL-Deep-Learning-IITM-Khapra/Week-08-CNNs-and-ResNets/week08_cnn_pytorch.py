#!/usr/bin/env python3
"""Week 08 PyTorch Lab: Conv2D Shape, Params & Residual Block."""
import torch
import torch.nn as nn


def run_tests() -> None:
    conv = nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1, bias=True)
    x = torch.randn(1, 3, 32, 32)
    y = conv(x)
    assert y.shape == (1, 64, 16, 16)
    assert sum(p.numel() for p in conv.parameters()) == 1792

    dilated = nn.Conv2d(1, 1, kernel_size=3, dilation=2, padding=0, stride=1)
    assert dilated(torch.randn(1, 1, 28, 28)).shape == (1, 1, 24, 24)
    print("DL Week 08 CNNs & ResNets PyTorch Lab: ALL PASSED!")


if __name__ == "__main__":
    run_tests()
