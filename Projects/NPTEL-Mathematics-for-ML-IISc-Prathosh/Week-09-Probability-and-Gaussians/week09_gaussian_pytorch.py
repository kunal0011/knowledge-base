#!/usr/bin/env python3
"""Week 09 PyTorch Lab: Multivariate Gaussian Conditioning & Covariance."""
import math
import torch


def run_tests() -> None:
    Sigma = torch.tensor([[4.0, 2.0], [2.0, 4.0]], dtype=torch.float64)
    mu_1_given_2 = 0.0 + Sigma[0, 1] / Sigma[1, 1] * (2.0 - 0.0)
    var_1_given_2 = Sigma[0, 0] - Sigma[0, 1] ** 2 / Sigma[1, 1]
    assert math.isclose(mu_1_given_2.item(), 1.0, abs_tol=1e-9)
    assert math.isclose(var_1_given_2.item(), 3.0, abs_tol=1e-9)
    print("Math Week 09 Probability & Gaussians PyTorch Lab: ALL PASSED!")


if __name__ == "__main__":
    run_tests()
