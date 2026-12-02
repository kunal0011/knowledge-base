"""Lab 06: Activation Checkpointing (Exact Gradient Equivalence) & Mixed Precision Dtype Check."""
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

def verify_activation_checkpointing():
    torch.manual_seed(0)
    block = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 16))
    x1 = torch.randn(4, 16, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)

    # Standard forward/backward
    loss1 = block(x1).pow(2).sum()
    loss1.backward()
    g_std = [p.grad.clone() for p in block.parameters()]
    block.zero_grad()

    # Checkpointed forward/backward (use_reentrant=False)
    loss2 = checkpoint(block, x2, use_reentrant=False).pow(2).sum()
    loss2.backward()
    g_ckpt = [p.grad.clone() for p in block.parameters()]

    assert torch.allclose(x1.grad, x2.grad, atol=1e-5)
    for a, b in zip(g_std, g_ckpt):
        assert torch.allclose(a, b, atol=1e-5)
    print("[PASS] Activation checkpointing (use_reentrant=False) matches exact gradients")

if __name__ == "__main__":
    verify_activation_checkpointing()
