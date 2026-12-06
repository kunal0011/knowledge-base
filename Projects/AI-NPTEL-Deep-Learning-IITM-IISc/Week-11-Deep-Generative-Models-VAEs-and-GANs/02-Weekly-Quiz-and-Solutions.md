# Week 11: NPTEL Quiz & Worked Solutions

> **Navigation:** [← Lecture Notes](./01-Lecture-Notes.md) | [Course Home](../README.md) | [Python Lab →](./week11_vae_gan.py)

### Q1 [NAT] — VAE KL Divergence
A 1D VAE encoder outputs $\mu = 2.0$, $\sigma = 1.0$. Compute $D_{\text{KL}}(\mathcal{N}(2, 1) \,\|\, \mathcal{N}(0, 1))$ in nats.
<details><summary>Solution</summary>$\frac{1}{2}(2^2 + 1^2 - 1 - \ln 1^2) = \frac{1}{2}(4) = \mathbf{2.0}$ nats.</details>

### Q2 [NAT] — Optimal GAN Discriminator
At point $\mathbf{x}$, $p_{\text{data}}(\mathbf{x}) = 0.75$ and $p_g(\mathbf{x}) = 0.25$. Compute $D^*(\mathbf{x})$.
<details><summary>Solution</summary>$D^*(\mathbf{x}) = \frac{0.75}{0.75 + 0.25} = \mathbf{0.75}$.</details>
