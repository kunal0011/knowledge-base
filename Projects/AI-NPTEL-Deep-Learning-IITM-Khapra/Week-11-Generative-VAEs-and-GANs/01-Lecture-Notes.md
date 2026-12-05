# Week 11: Deep Generative Models — VAEs (ELBO & Reparameterization) and GANs

> **Course:** Deep Learning (IIT Madras — Prof. Mitesh Khapra NPTEL Style)  
> **Prerequisites:** [Week 06: Autoencoders](../Week-06-Autoencoders-PCA-and-MidSem/01-Lecture-Notes.md), [Week 10: Transformers](../Week-10-Attention-and-Transformers/01-Lecture-Notes.md)  
> **Companion Lab:** [week11_vae_gan_pytorch.py](week11_vae_gan_pytorch.py)

---

## 1. Intuition & Motivation (101 Story)

A standard Autoencoder (Week 06) can reconstruct a training image $\mathbf{x}$, but it **cannot generate** realistic new images! Why? Because its latent space has "holes"—if you sample a random $\mathbf{z} \sim \mathcal{N}(0, I)$, the decoder produces blurry nonsense because the encoder never constrained where $\mathbf{z}$ lives.

How do we learn a true **generative model** $p_\theta(\mathbf{x})$ capable of sampling brand-new faces, molecules, or audio? Two iconic paradigms emerged:
1. **Variational Autoencoders (VAEs — Kingma & Welling, 2014):** Explicitly maximize a tractable lower bound (**ELBO**) on $\log p_\theta(\mathbf{x})$, forcing the latent space to look like a smooth Gaussian $\mathcal{N}(0, I)$ while reconstructing $\mathbf{x}$!
2. **Generative Adversarial Networks (GANs — Goodfellow et al., 2014):** Pit two networks against each other in a minimax game—a **Generator** (forger) trying to fool a **Discriminator** (detective) until fake samples are indistinguishable from real data!

---

## 2. Key Idea & Geometric Interpretation

### 2.1 Why VAEs Need Variational Inference & Reparameterization
We want to maximize data log-likelihood $\log p_\theta(\mathbf{x}) = \log \int p_\theta(\mathbf{x} \mid \mathbf{z}) p(\mathbf{z}) d\mathbf{z}$, which is **intractable** for neural decoders!
- Instead, introduce an **encoder (inference network)** $q_\phi(\mathbf{z} \mid \mathbf{x}) = \mathcal{N}(\boldsymbol{\mu}_\phi(\mathbf{x}), \text{diag}(\boldsymbol{\sigma}_\phi^2(\mathbf{x})))$ to approximate the intractable true posterior $p_\theta(\mathbf{z} \mid \mathbf{x})$.
- **Reparameterization Trick:** You cannot backpropagate through a random sampling node $\mathbf{z} \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\sigma}^2)$. Move the randomness *outside* the computational path: $\mathbf{z} = \boldsymbol{\mu} + \boldsymbol{\sigma} \odot \boldsymbol{\epsilon}$ where $\boldsymbol{\epsilon} \sim \mathcal{N}(0, I)$! Now gradients flow cleanly through $\boldsymbol{\mu}$ and $\boldsymbol{\sigma}$.

### 2.2 GANs: Implicit Density & Nash Equilibrium
GANs never write down $p_\theta(\mathbf{x})$ explicitly. Instead, $G_\theta(\mathbf{z})$ transforms $\mathbf{z} \sim \mathcal{N}(0, I)$ directly into $\mathbf{x}_{\text{fake}}$. At the optimal discriminator $D^*(\mathbf{x}) = \frac{p_{\text{data}}(\mathbf{x})}{p_{\text{data}}(\mathbf{x}) + p_g(\mathbf{x})}$, the generator's objective becomes minimizing the **Jensen-Shannon Divergence** $D_{\text{JS}}(p_{\text{data}} \| p_g)$, reaching a global minimum iff $p_g = p_{\text{data}}$.

---

## 3. Mathematical Formulation & Complete Derivations

### 3.1 Complete Derivation of the ELBO (Evidence Lower Bound)
For any distribution $q_\phi(\mathbf{z} \mid \mathbf{x})$ over latent $\mathbf{z}$:

$$
\begin{aligned}
\log p_\theta(\mathbf{x}) &= \mathbb{E}_{\mathbf{z} \sim q_\phi(\mathbf{z}\mid\mathbf{x})}\big[\log p_\theta(\mathbf{x})\big] \\
&= \mathbb{E}_{q_\phi}\left[\log \frac{p_\theta(\mathbf{x}, \mathbf{z})}{p_\theta(\mathbf{z} \mid \mathbf{x})}\right] \\
&= \mathbb{E}_{q_\phi}\left[\log \frac{p_\theta(\mathbf{x}, \mathbf{z})}{q_\phi(\mathbf{z} \mid \mathbf{x})} \cdot \frac{q_\phi(\mathbf{z} \mid \mathbf{x})}{p_\theta(\mathbf{z} \mid \mathbf{x})}\right] \\
&= \underbrace{\mathbb{E}_{q_\phi}\left[\log \frac{p_\theta(\mathbf{x}, \mathbf{z})}{q_\phi(\mathbf{z} \mid \mathbf{x})}\right]}_{\text{ELBO}(\theta, \phi; \mathbf{x})} + \underbrace{D_{\text{KL}}\big(q_\phi(\mathbf{z} \mid \mathbf{x}) \,\|\, p_\theta(\mathbf{z} \mid \mathbf{x})\big)}_{\ge 0}
\end{aligned}
$$

Since $D_{\text{KL}} \ge 0$, we have $\log p_\theta(\mathbf{x}) \ge \text{ELBO}(\theta, \phi; \mathbf{x})$! Now factor $p_\theta(\mathbf{x}, \mathbf{z}) = p_\theta(\mathbf{x} \mid \mathbf{z}) p(\mathbf{z})$ inside the ELBO:

$$
\text{ELBO}(\theta, \phi; \mathbf{x}) = \underbrace{\mathbb{E}_{\mathbf{z} \sim q_\phi(\mathbf{z}\mid\mathbf{x})}\big[\log p_\theta(\mathbf{x} \mid \mathbf{z})\big]}_{\text{Reconstruction likelihood}} - \underbrace{D_{\text{KL}}\big(q_\phi(\mathbf{z} \mid \mathbf{x}) \,\|\, p(\mathbf{z})\big)}_{\text{Prior regularization}}
$$

*(Equivalently, we can derive the exact same bound via Jensen's Inequality on $\log \int p_\theta(\mathbf{x}, \mathbf{z}) \frac{q_\phi(\mathbf{z}\mid\mathbf{x})}{q_\phi(\mathbf{z}\mid\mathbf{x})} d\mathbf{z}$.)*

### 3.2 Closed-Form KL Divergence Between Two Diagonal Gaussians
When $q_\phi(\mathbf{z} \mid \mathbf{x}) = \mathcal{N}(\boldsymbol{\mu}, \text{diag}(\boldsymbol{\sigma}^2))$ and $p(\mathbf{z}) = \mathcal{N}(\mathbf{0}, I)$ in $d$ dimensions:

$$
D_{\text{KL}}\big(\mathcal{N}(\boldsymbol{\mu}, \text{diag}(\boldsymbol{\sigma}^2)) \,\|\, \mathcal{N}(\mathbf{0}, I)\big) = \frac{1}{2} \sum_{j=1}^d \Big(\mu_j^2 + \sigma_j^2 - \log(\sigma_j^2) - 1\Big)
$$

Notice: when $\mu_j = 0$ and $\sigma_j^2 = 1$, $\frac{1}{2}(0 + 1 - 0 - 1) = 0$.

### 3.3 GAN Minimax Objective & Optimal Discriminator Proof (Goodfellow et al., 2014)

$$
\min_G \max_D \; V(D, G) = \mathbb{E}_{\mathbf{x} \sim p_{\text{data}}}\big[\log D(\mathbf{x})\big] + \mathbb{E}_{\mathbf{z} \sim p_{\mathbf{z}}}\big[\log(1 - D(G(\mathbf{z})))\big]
$$

**Optimal Discriminator $D_G^*(\mathbf{x})$ for fixed $G$:**
Write $V(D, G)$ as an integral over $\mathbf{x}$:

$$
V(D, G) = \int_{\mathbf{x}} \Big[p_{\text{data}}(\mathbf{x})\log D(\mathbf{x}) + p_g(\mathbf{x})\log\big(1 - D(\mathbf{x})\big)\Big] d\mathbf{x}
$$

For any $a, b > 0$, the scalar function $f(y) = a \log y + b \log(1 - y)$ on $(0, 1)$ has derivative $\frac{a}{y} - \frac{b}{1-y} = 0 \implies y^* = \frac{a}{a + b}$. Thus:

$$
D_G^*(\mathbf{x}) = \frac{p_{\text{data}}(\mathbf{x})}{p_{\text{data}}(\mathbf{x}) + p_g(\mathbf{x})}
$$

Plugging $D_G^*$ back into $V(D_G^*, G)$ and using $D_{\text{JS}}(P \| Q) = \frac{1}{2} D_{\text{KL}}(P \| \frac{P+Q}{2}) + \frac{1}{2} D_{\text{KL}}(Q \| \frac{P+Q}{2})$:

$$
V(D_G^*, G) = -\log 4 + 2 \, D_{\text{JS}}(p_{\text{data}} \| p_g)
$$

Since $D_{\text{JS}} \ge 0$ with equality iff $p_g = p_{\text{data}}$, the global minimum of the game is $-\log 4$!

---

## 4. Research Context & Landmark Papers

| Paper | Authors & Year | Key Contribution |
| :--- | :--- | :--- |
| **Auto-Encoding Variational Bayes (VAE)** | Kingma & Welling (2014) | Introduced ELBO + Reparameterization Trick for scalable latent-variable models. |
| **Generative Adversarial Networks** | Goodfellow et al. (2014) | Minimax game converging to Jensen-Shannon divergence minimization. |
| **Wasserstein GAN (WGAN)** | Arjovsky et al. (2017) | Replaced JS divergence with Earth-Mover (Wasserstein-1) distance to fix vanishing gradients & mode collapse. |

---

## 5. Worked Numericals

### Numerical 1: Closed-Form VAE KL Loss
A 2D VAE encoder outputs $\boldsymbol{\mu} = [1.0, 0.0]^T$ and $\log(\boldsymbol{\sigma}^2) = [0.0, \ln(4)]^T$ (so $\sigma_1^2 = 1.0, \sigma_2^2 = 4.0$). Compute $D_{\text{KL}}(q_\phi(\mathbf{z} \mid \mathbf{x}) \| \mathcal{N}(\mathbf{0}, I))$.

**Solution:**

$$
D_{\text{KL}} = \frac{1}{2}\Big[\big(1^2 + 1 - 0 - 1\big) + \big(0^2 + 4 - \ln(4) - 1\big)\Big] = \frac{1}{2}\big[1 + (3 - 1.3863)\big] = \frac{1}{2}(2.6137) = 1.3069 \text{ nats}
$$

### Numerical 2: Optimal GAN Discriminator & Game Value
At a point $\mathbf{x}$, $p_{\text{data}}(\mathbf{x}) = 0.6$ and $p_g(\mathbf{x}) = 0.2$. What is $D_G^*(\mathbf{x})$? And if $p_g = p_{\text{data}}$ everywhere, what is $V(D_G^*, G)$?

**Solution:**
- $D_G^*(\mathbf{x}) = \frac{0.6}{0.6 + 0.2} = \frac{0.6}{0.8} = 0.75$.
- When $p_g = p_{\text{data}}$ everywhere, $D_{\text{JS}} = 0$, so $V(D_G^*, G) = -\ln 4 \approx -1.3863$.

---

### Numerical 3: Reparameterization Trick & ELBO Evaluation

A 1D VAE encoder outputs $\mu = 1.0, \sigma = 0.5$ for input $x$, and we sample $\epsilon = 2.0$. Compute latent sample $z$, KL loss, and ELBO if $\log p_\theta(x \mid z) = -1.5$.

**Solution:**
1. Sample: $z = \mu + \sigma \epsilon = 1.0 + 0.5(2.0) = \mathbf{2.0}$.
2. KL: $\frac{1}{2}\big(1^2 + 0.25 - \ln(0.25) - 1\big) = \frac{1}{2}(0.25 + 1.3863) \approx \mathbf{0.8181}$.
3. ELBO: $\log p_\theta(x \mid z) - D_{\text{KL}} \approx -1.5 - 0.8181 = \mathbf{-2.3181}$.

### Numerical 4: Non-Saturating vs. Minimax GAN Generator Gradient

Suppose $D(G(z)) = 0.01$. Compare $\frac{\partial}{\partial D}\ln(1 - D)$ (minimax) vs. $\frac{\partial}{\partial D}[-\ln D]$ (non-saturating).

**Solution:**
- Minimax $\frac{\partial}{\partial D}\ln(1 - D) = -\frac{1}{1 - 0.01} \approx -1.01$ (nearly zero once multiplied by $D$'s tiny sigmoid slope!).
- Non-saturating $\frac{\partial}{\partial D}[-\ln D] = -\frac{1}{0.01} = \mathbf{-100.0}$ ($100\times$ stronger corrective signal!).

---

## 6. Common Pitfalls & Summary Checklist

- **Pitfall 1 — Posterior Collapse in VAEs:** If the decoder is too powerful (e.g., an autoregressive Transformer) or $\beta$ in $\beta$-VAE is too large, the encoder sets $q_\phi(\mathbf{z} \mid \mathbf{x}) = \mathcal{N}(0, I)$ ($D_{\text{KL}} = 0$) and the decoder ignores $\mathbf{z}$ completely!
- **Pitfall 2 — Mode Collapse & Non-Saturating Loss in GANs:** Minimizing $\log(1 - D(G(\mathbf{z})))$ has near-zero gradient when $D(G(\mathbf{z})) \approx 0$ (early training). In practice, train $G$ to maximize $\log D(G(\mathbf{z}))$ instead (non-saturating heuristic).

**Checklist:**
- [ ] Derive the ELBO and prove $\log p_\theta(\mathbf{x}) = \text{ELBO} + D_{\text{KL}}(q_\phi(\mathbf{z}\mid\mathbf{x}) \| p_\theta(\mathbf{z}\mid\mathbf{x}))$.
- [ ] Derive $D_G^*(\mathbf{x}) = \frac{p_{\text{data}}}{p_{\text{data}} + p_g}$ and $-\log 4 + 2 D_{\text{JS}}$.
- [ ] Run [week11_vae_gan_pytorch.py](week11_vae_gan_pytorch.py) to train a VAE and GAN on synthetic data.
