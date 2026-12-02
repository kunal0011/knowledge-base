#!/usr/bin/env python3
"""Week 02 PyTorch Lab: Exact Matrix Bellman Equations & Discounted Returns."""
import math
import torch


def solve_bellman_matrix(P_pi: torch.Tensor, r_pi: torch.Tensor, gamma: float) -> torch.Tensor:
    n = P_pi.shape[0]
    A = torch.eye(n, dtype=torch.float64) - gamma * P_pi
    return torch.linalg.solve(A, r_pi)


def run_tests() -> None:
    # Lecture Numerical 1
    P = torch.tensor([[0.6, 0.4], [0.2, 0.8]], dtype=torch.float64)
    r = torch.tensor([2.0, 4.0], dtype=torch.float64)
    v = solve_bellman_matrix(P, r, gamma=0.5)
    assert torch.allclose(v, torch.tensor([5.0, 7.5], dtype=torch.float64), atol=1e-9)

    # Quiz Q2
    P2 = torch.tensor([[0.5, 0.5], [0.0, 1.0]], dtype=torch.float64)
    r2 = torch.tensor([1.0, 0.0], dtype=torch.float64)
    v2 = solve_bellman_matrix(P2, r2, gamma=0.8)
    assert math.isclose(v2[0].item(), 5.0 / 3.0, abs_tol=1e-9)
    assert math.isclose(v2[1].item(), 0.0, abs_tol=1e-9)
    print("Week 02 MDP & Matrix Bellman PyTorch Lab: ALL PASSED!")


if __name__ == "__main__":
    run_tests()
