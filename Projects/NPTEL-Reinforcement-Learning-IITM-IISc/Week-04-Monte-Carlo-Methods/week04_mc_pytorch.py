#!/usr/bin/env python3
"""Week 04 PyTorch Lab: First-Visit MC & Weighted Importance Sampling."""
import math
import torch


def weighted_importance_sampling(rhos: torch.Tensor, returns: torch.Tensor) -> float:
    return float((rhos * returns).sum().item() / rhos.sum().clamp(min=1e-12).item())


def ordinary_importance_sampling(rhos: torch.Tensor, returns: torch.Tensor) -> float:
    return float((rhos * returns).mean().item())


def run_tests() -> None:
    rhos = torch.tensor([2.0, 0.5], dtype=torch.float64)
    rets = torch.tensor([10.0, 4.0], dtype=torch.float64)
    assert math.isclose(ordinary_importance_sampling(rhos, rets), 11.0, abs_tol=1e-9)
    assert math.isclose(weighted_importance_sampling(rhos, rets), 8.8, abs_tol=1e-9)
    print("Week 04 Monte Carlo & Importance Sampling PyTorch Lab: ALL PASSED!")


if __name__ == "__main__":
    run_tests()
