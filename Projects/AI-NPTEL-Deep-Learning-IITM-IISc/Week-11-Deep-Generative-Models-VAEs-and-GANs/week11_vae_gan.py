"""NPTEL DL Week 11 Lab: VAE KL Divergence & Optimal GAN Discriminator."""
import numpy as np


def main() -> None:
    mu, sigma = 2.0, 1.0
    kl = 0.5 * (mu**2 + sigma**2 - 1.0 - np.log(sigma**2))
    assert np.isclose(kl, 2.0)

    d_star = 0.75 / (0.75 + 0.25)
    assert np.isclose(d_star, 0.75)
    print("Week 11 VAEs & GANs verification passed!")


if __name__ == "__main__":
    main()
