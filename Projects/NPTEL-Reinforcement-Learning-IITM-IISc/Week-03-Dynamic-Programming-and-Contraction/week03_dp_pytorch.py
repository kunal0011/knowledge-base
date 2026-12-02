#!/usr/bin/env python3
"""Week 03 PyTorch Lab: Value Iteration & Policy Iteration."""
import torch


def value_iteration(P: torch.Tensor, R: torch.Tensor, gamma: float, num_iters: int = 50) -> tuple[torch.Tensor, torch.Tensor]:
    # P: [S, A, S], R: [S, A]
    S, A, _ = P.shape
    V = torch.zeros(S, dtype=torch.float64)
    for _ in range(num_iters):
        Q = R + gamma * torch.einsum("sas,s->sa", P, V) if False else R + gamma * (P @ V)
        V = Q.max(dim=1).values
    Q = R + gamma * (P @ V)
    policy = Q.argmax(dim=1)
    return V, policy


def run_tests() -> None:
    P = torch.tensor([
        [[1.0, 0.0], [0.0, 1.0]],
        [[0.0, 1.0], [1.0, 0.0]],
    ], dtype=torch.float64)
    R = torch.tensor([[2.0, 4.0], [1.0, 0.0]], dtype=torch.float64)

    V2, _ = value_iteration(P, R, gamma=0.5, num_iters=2)
    assert torch.allclose(V2, torch.tensor([4.5, 2.0], dtype=torch.float64), atol=1e-9)

    V3, _ = value_iteration(P, R, gamma=0.5, num_iters=3)
    assert torch.allclose(V3, torch.tensor([5.0, 2.25], dtype=torch.float64), atol=1e-9)
    print("Week 03 Dynamic Programming PyTorch Lab: ALL PASSED!")


if __name__ == "__main__":
    run_tests()
