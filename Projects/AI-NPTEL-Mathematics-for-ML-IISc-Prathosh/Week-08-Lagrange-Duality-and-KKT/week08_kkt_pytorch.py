#!/usr/bin/env python3
"""Week 08 PyTorch Lab: KKT Verification via Dual Ascent / Augmented Lagrangian."""
import math
import torch


def run_tests() -> None:
    # Minimize x1^2 + x2^2 s.t. x1 + x2 = 4 -> x*=[2, 2], nu*=-4
    x = torch.tensor([0.0, 0.0], dtype=torch.float64, requires_grad=True)
    nu = 0.0
    rho = 2.0
    for _ in range(100):
        h = x[0] + x[1] - 4.0
        aug_l = x[0] ** 2 + x[1] ** 2 + nu * h + 0.5 * rho * (h ** 2)
        g = torch.autograd.grad(aug_l, x)[0]
        with torch.no_grad():
            x -= 0.1 * g
            nu += rho * (x[0] + x[1] - 4.0).item()
    assert torch.allclose(x, torch.tensor([2.0, 2.0], dtype=torch.float64), atol=1e-4)
    assert math.isclose(nu, -4.0, abs_tol=1e-3)
    print("Math Week 08 Lagrange Duality & KKT PyTorch Lab: ALL PASSED!")


if __name__ == "__main__":
    run_tests()
