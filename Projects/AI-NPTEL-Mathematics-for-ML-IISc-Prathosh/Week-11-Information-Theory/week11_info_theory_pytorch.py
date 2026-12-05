#!/usr/bin/env python3
"""Week 11 PyTorch Lab: Entropy, Cross-Entropy & KL Divergence."""
import math
import torch


def run_tests() -> None:
    P = torch.tensor([0.5, 0.5], dtype=torch.float64)
    Q = torch.tensor([0.25, 0.75], dtype=torch.float64)
    h_p = -(P * torch.log2(P)).sum().item()
    kl = (P * torch.log2(P / Q)).sum().item()
    assert math.isclose(h_p, 1.0, abs_tol=1e-9)
    assert math.isclose(kl, 1.207518749639422 - 1.0, abs_tol=1e-6)
    print("Math Week 11 Information Theory PyTorch Lab: ALL PASSED!")


if __name__ == "__main__":
    run_tests()
