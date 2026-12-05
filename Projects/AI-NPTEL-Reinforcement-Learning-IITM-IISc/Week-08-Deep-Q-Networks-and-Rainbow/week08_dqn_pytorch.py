#!/usr/bin/env python3
"""Week 08 PyTorch Lab: Dueling Double DQN & Target Computation."""
import math
import torch
import torch.nn as nn


class DuelingQNet(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(obs_dim, 64), nn.ReLU())
        self.val = nn.Linear(64, 1)
        self.adv = nn.Linear(64, act_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.trunk(x)
        v = self.val(h)
        a = self.adv(h)
        return v + (a - a.mean(dim=-1, keepdim=True))


def run_tests() -> None:
    # Verify Double DQN vs DQN numerical
    q_online_next = torch.tensor([[5.0, 4.0]])
    q_target_next = torch.tensor([[3.0, 6.0]])
    r, gamma = 1.0, 0.9
    best_a = q_online_next.argmax(dim=1, keepdim=True)
    ddqn_target = r + gamma * q_target_next.gather(1, best_a).item()
    dqn_target = r + gamma * q_target_next.max().item()
    assert math.isclose(ddqn_target, 3.7, abs_tol=1e-9)
    assert math.isclose(dqn_target, 6.4, abs_tol=1e-9)

    net = DuelingQNet(4, 3)
    out = net(torch.randn(2, 4))
    assert out.shape == (2, 3)
    print("Week 08 Dueling Double DQN PyTorch Lab: ALL PASSED!")


if __name__ == "__main__":
    run_tests()
