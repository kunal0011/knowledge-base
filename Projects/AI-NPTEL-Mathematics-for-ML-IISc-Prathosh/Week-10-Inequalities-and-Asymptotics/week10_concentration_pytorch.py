#!/usr/bin/env python3
"""Week 10 PyTorch Lab: Hoeffding Sample Bound & CLT Empirical Check."""
import math
import torch


def run_tests() -> None:
    eps, delta = 0.1, 0.05
    n_req = math.ceil(math.log(2.0 / delta) / (2.0 * eps ** 2))
    assert n_req == 185

    torch.manual_seed(0)
    samples = torch.rand((5000, n_req), dtype=torch.float64)  # Uniform[0,1], mu=0.5
    means = samples.mean(dim=1)
    emp_prob = (torch.abs(means - 0.5) >= eps).double().mean().item()
    assert emp_prob < delta
    print(f"Math Week 10 Concentration PyTorch Lab: ALL PASSED! (n={n_req}, emp_prob={emp_prob:.4f} < {delta})")


if __name__ == "__main__":
    run_tests()
