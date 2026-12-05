# Chapters 17–18: Variational Autoencoders (VAEs) & Diffusion Models

| Field | Details |
|---|---|
| **Module** | [Deep Learning — Bishop & Bishop (2024)](../README.md) |
| **Book Chapters** | Chapters 17–18 |
| **Prerequisites** | [Ch 14–16 Latent Variables, GANs & Flows](../Ch14-16-Latent-Variables-GANs-and-Flows/01-Chapter-Notes.md) |
| **Companion Lab** | [ch17_18_vae_diffusion.py](ch17_18_vae_diffusion.py) |
| **Solved Numericals** | [02-Solved-Numericals.md](02-Solved-Numericals.md) |
| **Key Concepts** | ELBO, Variational Inference, Reparameterization Trick, DDPM Forward/Reverse Chains, Noise Prediction |

---

## 1. Chapter Overview & Visual Architecture

Chapters 17–18 cover the two workhorses of modern likelihood-based generative modeling: **Variational Autoencoders (VAEs)** and **Denoising Diffusion Probabilistic Models (DDPMs)**. VAEs learn a compressed latent space by maximizing the Evidence Lower Bound (ELBO) with the reparameterization trick, while Diffusion Models can be viewed as hierarchical VAEs with a fixed Gaussian noising schedule that enables stable, high-fidelity generation.

```mermaid
flowchart LR
    subgraph VAE["Variational Autoencoder (Ch 17)"]
        X1["Data x"] --> Enc["Encoder q_phi(z given x) -> (mu, sigma)"]
        Eps["Noise eps ~ N(0, I)"] --> Rep["z = mu + sigma * eps"]
        Enc --> Rep
        Rep --> Dec["Decoder p_theta(x given z) -> ELBO"]
    end
    subgraph DDPM["Diffusion Model (Ch 18)"]
        X0["Clean x_0"] -- "Forward q(x_t given x_0)" --> XT["Noisy x_t"]
        XT --> UNet["Noise Predictor eps_theta(x_t, t)"]
        UNet -- "Reverse Step p_theta(x_{t-1} given x_t)" --> X0
    end
```

---

## 2. Beginner Intuition

- **VAEs (Ch 17):** Introduce a latent code $\mathbf{z} \sim p(\mathbf{z}) = \mathcal{N}(\mathbf{0}, \mathbf{I})$ and a decoder $p_\theta(\mathbf{x} \mid \mathbf{z})$. Since the true posterior $p_\theta(\mathbf{z} \mid \mathbf{x})$ is intractable, we approximate it with an encoder $q_\phi(\mathbf{z} \mid \mathbf{x})$ and maximize a tractable lower bound (**ELBO**).
- **Diffusion Models (Ch 18):** Instead of mapping noise to data in one giant jump, **gradually add Gaussian noise** over $T$ steps until data becomes pure noise, then train a neural network to **predict the added noise $\mathbf{\epsilon}$** and reverse the process one small step at a time.

---

## 3. Core Mathematics & Derivations

### 3.1 The Evidence Lower Bound (ELBO)
For observation $\mathbf{x} \in \mathbb{R}^D$ and latent $\mathbf{z} \in \mathbb{R}^d$:

$$
\ln p_\theta(\mathbf{x}) = \underbrace{\mathbb{E}_{q_\phi(\mathbf{z}\mid\mathbf{x})}\!\left[\ln \frac{p_\theta(\mathbf{x},\mathbf{z})}{q_\phi(\mathbf{z}\mid\mathbf{x})}\right]}_{\text{ELBO}(\theta, \phi)} + \underbrace{D_{\text{KL}}\big(q_\phi(\mathbf{z}\mid\mathbf{x}) \,\Vert\, p_\theta(\mathbf{z}\mid\mathbf{x})\big)}_{\ge 0}.
$$

Rewriting the ELBO reveals the **Reconstruction vs. Regularization** trade-off:

$$
\text{ELBO} = \mathbb{E}_{q_\phi(\mathbf{z}\mid\mathbf{x})}[\ln p_\theta(\mathbf{x}\mid\mathbf{z})] - D_{\text{KL}}\big(q_\phi(\mathbf{z}\mid\mathbf{x}) \,\Vert\, p(\mathbf{z})\big).
$$

**Closed-form KL for diagonal Gaussian $q = \mathcal{N}(\mathbf{\mu}, \text{diag}(\mathbf{\sigma}^2))$ vs. $p = \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$:**

$$
D_{\text{KL}}(q \,\Vert\, p) = \frac{1}{2} \sum_{j=1}^d \big(\mu_j^2 + \sigma_j^2 - 1 - \ln \sigma_j^2\big).
$$

**Reparameterization Trick:** Sample $\mathbf{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$ and set $\mathbf{z} = \mathbf{\mu}_\phi(\mathbf{x}) + \mathbf{\sigma}_\phi(\mathbf{x}) \odot \mathbf{\epsilon}$ so gradients flow through $\mathbf{\mu}_\phi$ and $\mathbf{\sigma}_\phi$.

### 3.2 Denoising Diffusion Probabilistic Models (DDPM)
Let $\beta_t \in (0, 1)$ for $t = 1, \dots, T$ denote the **forward variance schedule** controlling how much Gaussian noise is injected at step $t$.
- **Forward step:** $q(\mathbf{x}_t \mid \mathbf{x}_{t-1}) = \mathcal{N}(\mathbf{x}_t \mid \sqrt{1 - \beta_t}\,\mathbf{x}_{t-1}, \beta_t \mathbf{I}_D)$.
- **Closed-form jump to any step $t$:** Let $\alpha_t = 1 - \beta_t$ and $\bar{\alpha}_t = \prod_{s=1}^t \alpha_s$:

$$
\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\,\mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t}\,\mathbf{\epsilon}, \qquad \mathbf{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_D).
$$

- **Simplified DDPM Training Objective:** Train $\mathbf{\epsilon}_\theta(\mathbf{x}_t, t)$ to minimize:

$$
\mathcal{L}_{\text{simple}} = \mathbb{E}_{t, \mathbf{x}_0, \mathbf{\epsilon}}\!\left[\Vert\mathbf{\epsilon} - \mathbf{\epsilon}_\theta(\sqrt{\bar{\alpha}_t}\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\mathbf{\epsilon}, t)\Vert_2^2\right].
$$

### 3.3 Step-by-Step "Trivial" Details Explained
1. **Why can't we differentiate through $\mathbf{z} \sim \mathcal{N}(\mu, \sigma^2)$ directly?**
   Because sampling is a stochastic node; backpropagation cannot compute $\frac{\partial \mathbf{z}}{\partial \mu}$ through a random number generator. Moving the randomness into $\epsilon \sim \mathcal{N}(0, 1)$ makes $\mathbf{z} = \mu + \sigma \epsilon$ a deterministic, differentiable function of $(\mu, \sigma)$ for fixed $\epsilon$.
2. **Why does $\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\mathbf{\epsilon}$ preserve unit variance when $\mathbf{x}_0$ has unit variance?**
   Because $(\sqrt{\bar{\alpha}_t})^2 + (\sqrt{1-\bar{\alpha}_t})^2 = \bar{\alpha}_t + (1 - \bar{\alpha}_t) = 1$. This is the variance-preserving (VP) property of DDPMs.
3. **How does predicting noise $\mathbf{\epsilon}_\theta$ relate to the score function $\nabla_{\mathbf{x}_t} \ln q(\mathbf{x}_t \mid \mathbf{x}_0)$?**
   Since $q(\mathbf{x}_t \mid \mathbf{x}_0) = \mathcal{N}(\sqrt{\bar{\alpha}_t}\mathbf{x}_0, (1-\bar{\alpha}_t)\mathbf{I})$, its gradient is $-\frac{\mathbf{x}_t - \sqrt{\bar{\alpha}_t}\mathbf{x}_0}{1-\bar{\alpha}_t} = -\frac{\mathbf{\epsilon}}{\sqrt{1-\bar{\alpha}_t}}$. Predicting noise is literally predicting the scaled score.

---

## 4. Algorithms, Failure Modes & Edge Cases

### Log-Variance Parameterization in VAEs
Encoders output $\log \mathbf{\sigma}^2$ rather than $\mathbf{\sigma}$ directly because $\sigma_j > 0$ is required for valid Gaussians and $\ln \sigma_j^2$ appears in the KL term; exponentiating $\exp(\frac{1}{2}\log \sigma_j^2)$ guarantees positivity and numerical smoothness.

### Common Failure Modes
- **Posterior Collapse in VAEs:** When the decoder $p_\theta(\mathbf{x} \mid \mathbf{z})$ is very expressive (e.g., an autoregressive decoder), the model minimizes KL by setting $q_\phi(\mathbf{z} \mid \mathbf{x}) \approx p(\mathbf{z})$, ignoring $\mathbf{z}$ completely. Mitigate with KL annealing (warm-up) or free-bits thresholds.
- **Blurry VAE Reconstructions:** Factorized Gaussian decoders $p_\theta(\mathbf{x} \mid \mathbf{z}) = \mathcal{N}(\hat{\mathbf{x}}, \sigma^2 \mathbf{I})$ correspond to pixelwise MSE, which averages over multi-modal uncertainty.
- **Slow DDPM Sampling & Schedule Sensitivity:** Standard DDPM requires $T \approx 1000$ sequential reverse steps; accelerated ODE/SDE samplers (DDIM, DPM-Solver) reduce this to 10–50 steps. Linear $\beta_t$ schedules can destroy signal too quickly at high resolutions compared to cosine schedules.

---

## 5. Lab & Companion Walkthrough

- **Solved Numericals ([02-Solved-Numericals.md](02-Solved-Numericals.md)):** Computes (1) closed-form diagonal Gaussian KL divergence and ELBO, and (2) the DDPM forward noising closed form $\mathbf{x}_t$ at step $t=2$.
- **Python Verification Lab ([ch17_18_vae_diffusion.py](ch17_18_vae_diffusion.py)):** Verifies `VAE KL`, `ELBO`, `DDPM x2`, and `ddpm_loss` numerically.

---

## 6. Summary & Key Takeaways

- **ELBO bridges intractable posteriors:** Maximizing ELBO simultaneously improves reconstruction and tightens $q_\phi(\mathbf{z} \mid \mathbf{x})$ toward the true posterior $p_\theta(\mathbf{z} \mid \mathbf{x})$.
- **Reparameterization enables end-to-end backprop:** Isolating $\mathbf{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ lets gradients pass cleanly through $\mathbf{\mu}_\phi$ and $\mathbf{\sigma}_\phi$.
- **DDPMs decompose generation into small denoising steps:** The closed-form $\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\mathbf{\epsilon}$ allows random-step training without simulating the full Markov chain.
- **Noise prediction equals score matching:** $\mathbf{\epsilon}_\theta(\mathbf{x}_t, t) \propto -\nabla_{\mathbf{x}_t} \ln q(\mathbf{x}_t \mid \mathbf{x}_0)$.

---
← [Previous: Ch 14–16 Latent Variables, GANs & Flows](../Ch14-16-Latent-Variables-GANs-and-Flows/01-Chapter-Notes.md) | [Module Index](../README.md) | [Next: Ch 19–20 Foundation Models & Alignment →](../Ch19-20-Foundation-Models-and-Alignment/01-Chapter-Notes.md)
