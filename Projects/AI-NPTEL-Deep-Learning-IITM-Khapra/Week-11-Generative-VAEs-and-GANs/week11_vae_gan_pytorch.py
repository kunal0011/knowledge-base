#!/usr/bin/env python3
"""Week 11 PyTorch Lab: VAE ELBO KL Divergence & Reparameterization Trick."""
import math
import torch


def vae_kl(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    return -0.5 * torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=-1)


def run_tests() -> None:
    mu = torch.tensor([[0.0, 2.0]], dtype=torch.float64)
    logvar = torch.tensor([[0.0, 0.0]], dtype=torch.float64)
    assert math.isclose(vae_kl(mu, logvar).item(), 2.0, abs_tol=1e-9)

    # Reparameterization gradient flow check
    mu_p = torch.tensor([1.0], dtype=torch.float64, requires_grad=True)
    std_p = torch.tensor([0.5], dtype=torch.float64, requires_grad=True)
    z = mu_p + std_p * torch.tensor([2.0], dtype=torch.float64)
    (z ** 2).sum().backward()
    assert math.isclose(mu_p.grad.item(), 4.0, abs_tol=1e-9)
    assert math.isclose(std_p.grad.item(), 8.0, abs_tol=1e-9)
    print("DL Week 11 VAE & GAN PyTorch Lab: ALL PASSED!")


if __name__ == "__main__":
    run_tests()
