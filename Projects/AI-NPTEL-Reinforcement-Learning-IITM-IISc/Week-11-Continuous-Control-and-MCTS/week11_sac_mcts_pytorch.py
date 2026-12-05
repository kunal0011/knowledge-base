#!/usr/bin/env python3
"""Week 11 PyTorch Lab: SAC Soft Bellman Target & AlphaZero PUCT Selection."""
import math
import torch


def run_tests() -> None:
    # SAC Soft Target numerical
    q_min = min(12.0, 10.0)
    y = 2.0 + 0.9 * (q_min - 0.2 * (-2.5))
    assert math.isclose(y, 11.45, abs_tol=1e-9)

    # PUCT numerical
    Q = torch.tensor([0.60, 0.40], dtype=torch.float64)
    P = torch.tensor([0.25, 0.60], dtype=torch.float64)
    N = torch.tensor([9.0, 3.0], dtype=torch.float64)
    c_puct = 1.5
    puct = Q + c_puct * P * (math.sqrt(16.0) / (1.0 + N))
    assert torch.allclose(puct, torch.tensor([0.75, 1.30], dtype=torch.float64), atol=1e-9)
    assert int(puct.argmax().item()) == 1
    print("Week 11 SAC & MCTS PUCT PyTorch Lab: ALL PASSED!")


if __name__ == "__main__":
    run_tests()
