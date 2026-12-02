#!/usr/bin/env python3
"""Week 12 PyTorch Lab: DPO Loss & DeepSeek-R1 GRPO Group Advantage."""
import math
import torch
import torch.nn.functional as F


def dpo_loss(logp_w: torch.Tensor, logp_l: torch.Tensor, ref_w: torch.Tensor, ref_l: torch.Tensor, beta: float = 0.1) -> torch.Tensor:
    logits = beta * ((logp_w - ref_w) - (logp_l - ref_l))
    return -F.logsigmoid(logits).mean()


def grpo_advantages(rewards: torch.Tensor, eps: float = 0.0) -> torch.Tensor:
    mean = rewards.mean()
    std = rewards.std(unbiased=False)
    return (rewards - mean) / (std + eps)


def run_tests() -> None:
    # Lecture DPO: beta=0.1, diff_w=2.0, diff_l=-1.0 -> -log(sigmoid(0.3)) ~ 0.5544
    loss = dpo_loss(torch.tensor([2.0], dtype=torch.float64), torch.tensor([-1.0], dtype=torch.float64),
                    torch.tensor([0.0], dtype=torch.float64), torch.tensor([0.0], dtype=torch.float64), beta=0.1)
    assert math.isclose(loss.item(), -math.log(1.0 / (1.0 + math.exp(-0.3))), abs_tol=1e-9)

    # Lecture GRPO: [1, 0, 1, 0] -> [1, -1, 1, -1]
    adv1 = grpo_advantages(torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=torch.float64))
    assert torch.allclose(adv1, torch.tensor([1.0, -1.0, 1.0, -1.0], dtype=torch.float64), atol=1e-9)

    # Final Exam Q6: [1, 1, 1, 0]
    adv2 = grpo_advantages(torch.tensor([1.0, 1.0, 1.0, 0.0], dtype=torch.float64))
    assert math.isclose(adv2[0].item(), 1.0 / math.sqrt(3.0), abs_tol=1e-6)
    assert math.isclose(adv2[3].item(), -math.sqrt(3.0), abs_tol=1e-6)
    print("Week 12 DPO & GRPO PyTorch Lab: ALL PASSED!")


if __name__ == "__main__":
    run_tests()
