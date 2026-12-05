"""Bishop & Bishop (2024) Ch 17-18 Lab: VAE KL/ELBO and DDPM Forward Noising."""
import numpy as np


def main() -> None:
    # Numerical 1: VAE KL Divergence & ELBO
    mu = np.array([1.0, -0.5])
    sigma = np.array([0.5, 1.0])
    kl = 0.5 * np.sum(mu**2 + sigma**2 - 1.0 - np.log(sigma**2))
    recon_ll = -2.50
    elbo = recon_ll - kl
    print(f"VAE KL = {kl:.5f}, ELBO = {elbo:.5f}")
    assert np.isclose(kl, 0.943147, atol=1e-4)

    # Numerical 2: DDPM Forward Noising & Loss
    betas = np.array([0.1, 0.2])
    alphas = 1.0 - betas
    alpha_bar_2 = np.prod(alphas)
    x0 = np.array([2.0, -1.0])
    eps = np.array([0.5, -0.5])
    x2 = np.sqrt(alpha_bar_2) * x0 + np.sqrt(1.0 - alpha_bar_2) * eps
    eps_pred = np.array([0.4, -0.6])
    ddpm_loss = np.sum((eps - eps_pred) ** 2)
    print(f"DDPM x2 = {x2.round(5)}, loss = {ddpm_loss:.4f}")
    assert np.allclose(x2, [1.96163, -1.11310], atol=1e-4)
    assert np.isclose(ddpm_loss, 0.02)
    print("Ch17-18 verification passed!")


if __name__ == "__main__":
    main()
