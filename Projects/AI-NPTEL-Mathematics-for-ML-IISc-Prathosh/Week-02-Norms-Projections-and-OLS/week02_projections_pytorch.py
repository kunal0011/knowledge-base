#!/usr/bin/env python3
"""Week 02 PyTorch Lab: Orthogonal Projection Matrix & Normal Equations."""
import torch


def run_tests() -> None:
    X = torch.tensor([[1.0, 1.0], [1.0, 2.0], [1.0, 3.0]], dtype=torch.float64)
    y = torch.tensor([2.0, 3.0, 5.0], dtype=torch.float64)
    P = X @ torch.linalg.inv(X.T @ X) @ X.T
    assert torch.allclose(P @ P, P, atol=1e-9)  # idempotent
    assert torch.allclose(P.T, P, atol=1e-9)    # symmetric
    assert torch.isclose(torch.trace(P), torch.tensor(2.0, dtype=torch.float64), atol=1e-9)
    w_hat = torch.linalg.solve(X.T @ X, X.T @ y)
    assert torch.allclose(w_hat, torch.tensor([1.0 / 3.0, 1.5], dtype=torch.float64), atol=1e-9)
    print("Math Week 02 Projections & OLS PyTorch Lab: ALL PASSED!")


if __name__ == "__main__":
    run_tests()
