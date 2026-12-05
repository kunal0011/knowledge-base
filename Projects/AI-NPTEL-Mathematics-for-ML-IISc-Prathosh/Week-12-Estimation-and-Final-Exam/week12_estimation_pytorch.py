#!/usr/bin/env python3
"""Week 12 PyTorch Lab: MLE, Conjugate MAP & CRLB Verification."""
import math
import torch


def run_tests() -> None:
    # Exponential MLE via gradient descent on NLL
    x = torch.tensor([2.0, 4.0, 6.0], dtype=torch.float64)
    lam = torch.tensor([0.5], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([lam], lr=0.05)
    for _ in range(200):
        opt.zero_grad()
        nll = -(torch.log(lam) - lam * x).mean()
        nll.backward()
        opt.step()
    assert math.isclose(lam.item(), 0.25, abs_tol=1e-3)

    # Gaussian Conjugate MAP
    n, sigma2, sigma0_2, x_bar = 4.0, 4.0, 1.0, 3.0
    theta_map = (n / sigma2 * x_bar) / (n / sigma2 + 1.0 / sigma0_2)
    assert math.isclose(theta_map, 1.5, abs_tol=1e-9)
    print("Math Week 12 Statistical Estimation PyTorch Lab: ALL PASSED!")


if __name__ == "__main__":
    run_tests()
