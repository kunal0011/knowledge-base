# Week 11: Deep Generative Models — VAEs & GANs

> **Navigation:** [← Week 10](../Week-10-Attention-Seq2Seq-and-Transformers/01-Lecture-Notes.md) | [Course Home](../README.md) | [Quiz & Solutions →](./02-Weekly-Quiz-and-Solutions.md) | [Python Lab →](./week11_vae_gan.py)

## 1. Beginner Intuition
Discriminative models learn $P(y \mid \mathbf{x})$; **generative models** learn $P(\mathbf{x})$ so we can synthesize new images, audio, or molecules. **VAEs** maximize a tractable lower bound on $\ln P(\mathbf{x})$, while **GANs** pit a Generator against a Discriminator in a minimax game.

## 2. Core Mathematics

### 2.1 Variational Autoencoders (ELBO & Reparameterization)
$$\ln p_\theta(\mathbf{x}) \ge \text{ELBO} = \mathbb{E}_{q_\phi(\mathbf{z}\mid\mathbf{x})}[\ln p_\theta(\mathbf{x}\mid\mathbf{z})] - D_{\text{KL}}\big(q_\phi(\mathbf{z}\mid\mathbf{x}) \,\|\, p(\mathbf{z})\big).$$
- **Closed-form KL** for $\mathcal{N}(\boldsymbol{\mu}, \text{diag}(\boldsymbol{\sigma}^2))$ vs. $\mathcal{N}(\mathbf{0}, \mathbf{I})$: $\frac{1}{2}\sum_j (\mu_j^2 + \sigma_j^2 - 1 - \ln \sigma_j^2)$.
- **Reparameterization Trick:** $\mathbf{z} = \boldsymbol{\mu} + \boldsymbol{\sigma} \odot \boldsymbol{\epsilon}$, $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$.

### 2.2 Generative Adversarial Networks (GANs)
$$\min_G \max_D V(D, G) = \mathbb{E}_{\mathbf{x}\sim p_{\text{data}}}[\ln D(\mathbf{x})] + \mathbb{E}_{\mathbf{z}\sim p_z}[\ln(1 - D(G(\mathbf{z})))].$$
Optimal discriminator: $D^*(\mathbf{x}) = \frac{p_{\text{data}}(\mathbf{x})}{p_{\text{data}}(\mathbf{x}) + p_g(\mathbf{x})}$, yielding $V(D^*, G) = 2\,\text{JSD}(p_{\text{data}} \| p_g) - \ln 4$.

---

## 3. Step-by-Step "Trivial" Details Explained
1. **Why do VAEs produce slightly blurry images compared to GANs?**
   VAEs minimize reverse-like reconstruction MSE + KL against a unimodal Gaussian, averaging over uncertain pixels; GANs use an adversarial discriminator that penalizes blurry averages even if sharp samples risk mode collapse!
2. **How does Wasserstein GAN (WGAN) fix vanishing GAN gradients?**
   JSD saturates at $\ln 2$ when $p_{\text{data}}$ and $p_g$ don't overlap; Earth Mover's (Wasserstein-1) distance remains smooth and linear even for disjoint supports (enforced via 1-Lipschitz critic!).
