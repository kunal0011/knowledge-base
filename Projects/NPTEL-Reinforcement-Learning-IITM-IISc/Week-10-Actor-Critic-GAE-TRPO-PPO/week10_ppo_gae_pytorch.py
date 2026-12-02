#!/usr/bin/env python3
"""Week 10 PyTorch Lab: GAE(lambda) & PPO-Clip Objective."""
import math
import torch


def compute_gae(deltas: torch.Tensor, gamma: float, lam: float) -> torch.Tensor:
    adv = torch.zeros_like(deltas)
    gae = 0.0
    for t in range(len(deltas) - 1, -1, -1):
        gae = deltas[t].item() + gamma * lam * gae
        adv[t] = gae
    return adv


def ppo_clip_obj(ratio: torch.Tensor, adv: torch.Tensor, eps: float = 0.2) -> torch.Tensor:
    unclipped = ratio * adv
    clipped = torch.clamp(ratio, 1.0 - eps, 1.0 + eps) * adv
    return torch.minimum(unclipped, clipped)


def run_tests() -> None:
    adv = compute_gae(torch.tensor([1.0, 2.0, 5.0], dtype=torch.float64), gamma=0.8, lam=0.5)
    assert torch.allclose(adv, torch.tensor([2.6, 4.0, 5.0], dtype=torch.float64), atol=1e-9)

    assert math.isclose(ppo_clip_obj(torch.tensor(1.5, dtype=torch.float64), torch.tensor(2.0, dtype=torch.float64), 0.2).item(), 2.4, abs_tol=1e-9)
    assert math.isclose(ppo_clip_obj(torch.tensor(0.6, dtype=torch.float64), torch.tensor(-5.0, dtype=torch.float64), 0.2).item(), -4.0, abs_tol=1e-9)
    print("Week 10 Actor-Critic, GAE & PPO-Clip PyTorch Lab: ALL PASSED!")


if __name__ == "__main__":
    run_tests()
