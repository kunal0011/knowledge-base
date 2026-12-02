#!/usr/bin/env python3
"""Week 12 PyTorch Lab: DDPM Forward Noising & LoRA Linear Layer."""
import math
import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, in_f: int, out_f: int, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = nn.Linear(in_f, out_f, bias=False)
        self.base.weight.requires_grad_(False)
        self.A = nn.Parameter(torch.randn(r, in_f) * 0.01)
        self.B = nn.Parameter(torch.zeros(out_f, r))
        self.scale = alpha / r

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale


def run_tests() -> None:
    # DDPM Forward Noising numerical
    alpha_bar = 0.36
    x_t = math.sqrt(alpha_bar) * 5.0 + math.sqrt(1.0 - alpha_bar) * (-2.0)
    assert math.isclose(x_t, 1.4, abs_tol=1e-9)

    lora = LoRALinear(1024, 2048, r=16)
    trainable = sum(p.numel() for p in lora.parameters() if p.requires_grad)
    assert trainable == 49152
    assert lora(torch.randn(2, 1024)).shape == (2, 2048)
    print("DL Week 12 DDPM & LoRA PyTorch Lab: ALL PASSED!")


if __name__ == "__main__":
    run_tests()
