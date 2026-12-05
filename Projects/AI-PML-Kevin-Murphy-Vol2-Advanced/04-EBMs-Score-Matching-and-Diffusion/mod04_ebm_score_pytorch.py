"""Module 04 PyTorch Lab: Langevin Dynamics Sampling from a Score Function."""
import math
import torch

def verify_langevin_sampling():
    torch.manual_seed(0)
    mu_true, var_true = 3.0, 2.0
    score_fn = lambda x: -(x - mu_true) / var_true
    x = torch.zeros(2000)
    eps = 0.05
    for _ in range(300):
        noise = torch.randn_like(x)
        x = x + 0.5 * eps * score_fn(x) + math.sqrt(eps) * noise
    assert abs(x.mean().item() - mu_true) < 0.15
    assert abs(x.var().item() - var_true) < 0.25
    print(f"[PASS] Langevin dynamics: mean={x.mean().item():.3f}, var={x.var().item():.3f}")

if __name__ == "__main__":
    verify_langevin_sampling()
