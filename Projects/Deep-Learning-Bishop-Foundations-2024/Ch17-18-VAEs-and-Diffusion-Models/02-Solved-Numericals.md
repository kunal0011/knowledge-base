# Chapters 17–18: Solved Numericals

## Numerical 1: Closed-Form VAE KL Divergence & ELBO
Suppose encoder outputs $\boldsymbol{\mu} = [1.0, -0.5]$ and $\boldsymbol{\sigma} = [0.5, 1.0]$ for a 2D latent space ($p(\mathbf{z}) = \mathcal{N}(\mathbf{0}, \mathbf{I}_2)$):
- Term $j=1$: $\frac{1}{2}(1.0^2 + 0.5^2 - 1 - \ln(0.25)) = \frac{1}{2}(0.25 + 1.38629) = 0.81815$.
- Term $j=2$: $\frac{1}{2}((-0.5)^2 + 1.0^2 - 1 - \ln(1.0)) = \frac{1}{2}(0.25) = 0.12500$.
- Total $D_{\text{KL}}(q \,\|\, p) = 0.81815 + 0.12500 = 0.94315$ nats.
- If expected reconstruction log-likelihood $\mathbb{E}_q[\ln p_\theta(\mathbf{x}\mid\mathbf{z})] = -2.50$, then:
  $$\text{ELBO} = -2.50 - 0.94315 = -3.44315\text{ nats}.$$

## Numerical 2: DDPM Forward Noising Closed Form
Suppose $\beta_1 = 0.1$, $\beta_2 = 0.2$, so $\alpha_1 = 0.9$, $\alpha_2 = 0.8$, and $\bar{\alpha}_2 = 0.9 \times 0.8 = 0.72$.
Given $\mathbf{x}_0 = [2.0, -1.0]$ and sampled noise $\boldsymbol{\epsilon} = [0.5, -0.5]$:
- Signal scale: $\sqrt{\bar{\alpha}_2} = \sqrt{0.72} \approx 0.84853$.
- Noise scale: $\sqrt{1 - \bar{\alpha}_2} = \sqrt{0.28} \approx 0.52915$.
- Noisy state: $\mathbf{x}_2 = 0.84853[2.0, -1.0] + 0.52915[0.5, -0.5] = [1.96163, -1.11310]$.
- If the network predicts $\boldsymbol{\epsilon}_\theta = [0.4, -0.6]$, the DDPM MSE loss on this sample is:
  $$\|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta\|^2 = (0.5 - 0.4)^2 + (-0.5 - (-0.6))^2 = 0.01 + 0.01 = 0.02.$$
