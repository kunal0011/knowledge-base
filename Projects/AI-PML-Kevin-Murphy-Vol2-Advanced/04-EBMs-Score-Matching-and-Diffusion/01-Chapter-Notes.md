# Module 04: Energy-Based Models (EBMs), Score Matching, Langevin Dynamics, and Diffusion / SDEs

> **Book:** Kevin P. Murphy, *Probabilistic Machine Learning: Advanced Topics* (Vol. 2, MIT Press, 2023), Part III (Ch. 24–25)  
> **Companion Lab:** [mod04_ebm_score_pytorch.py](mod04_ebm_score_pytorch.py)

---

## 1. Intuition & Engineering Motivation

An **Energy-Based Model (EBM)** assigns a scalar energy $E_\theta(\mathbf{x}) \in \mathbb{R}$ to every point $\mathbf{x} \in \mathbb{R}^D$ (low energy = high probability):

$$
p_\theta(\mathbf{x}) = \frac{\exp\big(-E_\theta(\mathbf{x})\big)}{Z_\theta}, \qquad Z_\theta = \int_{\mathbb{R}^D} \exp\big(-E_\theta(\mathbf{x})\big)\, d\mathbf{x}
$$

Why is training EBMs with Maximum Likelihood hard?
Differentiating $\log p_\theta(\mathbf{x}) = -E_\theta(\mathbf{x}) - \log Z_\theta$ gives two opposing forces (**Positive vs. Negative Phase**):

$$
\nabla_\theta \log p_\theta(\mathbf{x}) = -\nabla_\theta E_\theta(\mathbf{x}) + \mathbb{E}_{\mathbf{x}' \sim p_\theta}\big[\nabla_\theta E_\theta(\mathbf{x}')\big]
$$

- **Positive phase:** Push energy *down* on real data $\mathbf{x}$.
- **Negative phase:** Push energy *up* on hallucinated model samples $\mathbf{x}' \sim p_\theta$—requiring expensive MCMC at every gradient step!

**Score Matching & Diffusion Models** completely eliminate $Z_\theta$ by learning the **Stein Score** $\mathbf{s}_\theta(\mathbf{x}) \triangleq \nabla_{\mathbf{x}} \log p_\theta(\mathbf{x}) = -\nabla_{\mathbf{x}} E_\theta(\mathbf{x})$—since $\nabla_{\mathbf{x}} \log Z_\theta = \mathbf{0}$!

---

## 2. Rigorous Mathematical Formulations & Complete Derivations

### 2.1 Implicit Score Matching (Hyvärinen, 2005) — Complete Integration-by-Parts Proof
We want to minimize the **Fisher Divergence** between data distribution $p$ and model $p_\theta$:

$$
D_F(p \| p_\theta) = \frac{1}{2} \mathbb{E}_{p(\mathbf{x})}\Big[\big\|\nabla_{\mathbf{x}} \log p(\mathbf{x}) - \mathbf{s}_\theta(\mathbf{x})\big\|_2^2\Big]
$$

Expand the square:

$$
D_F(p \| p_\theta) = \frac{1}{2}\mathbb{E}_p\big[\|\nabla_{\mathbf{x}} \log p\|_2^2\big] + \frac{1}{2}\mathbb{E}_p\big[\|\mathbf{s}_\theta(\mathbf{x})\|_2^2\big] - \sum_{d=1}^D \int p(\mathbf{x}) \frac{\partial \log p(\mathbf{x})}{\partial x_d} s_{\theta, d}(\mathbf{x})\, d\mathbf{x}
$$

In the cross term, use $p(\mathbf{x})\frac{\partial \log p(\mathbf{x})}{\partial x_d} = \frac{\partial p(\mathbf{x})}{\partial x_d}$ and integrate by parts over $x_d$ (assuming $p(\mathbf{x}) s_{\theta, d}(\mathbf{x}) \to 0$ as $|x_d| \to \infty$):

$$
-\int p(\mathbf{x}) \frac{\partial \log p(\mathbf{x})}{\partial x_d} s_{\theta, d}(\mathbf{x})\, d\mathbf{x} = -\int \frac{\partial p(\mathbf{x})}{\partial x_d} s_{\theta, d}(\mathbf{x})\, d\mathbf{x} = +\int p(\mathbf{x}) \frac{\partial s_{\theta, d}(\mathbf{x})}{\partial x_d}\, d\mathbf{x}
$$

Summing over $d = 1, \dots, D$ and dropping the constant $\frac{1}{2}\mathbb{E}_p[\|\nabla \log p\|_2^2]$ yields **Hyvärinen's Score Matching Objective**:

$$
J_{\text{ISM}}(\theta) = \mathbb{E}_{p(\mathbf{x})}\left[\text{tr}\big(\nabla_{\mathbf{x}} \mathbf{s}_\theta(\mathbf{x})\big) + \frac{1}{2}\|\mathbf{s}_\theta(\mathbf{x})\|_2^2\right]
$$

**Bottleneck:** Computing the exact Jacobian trace $\text{tr}(\nabla_{\mathbf{x}}\mathbf{s}_\theta(\mathbf{x}))$ takes $D$ backprop passes! (**Sliced Score Matching** approximates it via Hutchinson's estimator $\mathbf{v}^T \nabla_{\mathbf{x}}\mathbf{s}_\theta(\mathbf{x}) \mathbf{v}$ in 1 pass.)

### 2.2 Denoising Score Matching (Vincent, 2011) & Tweedie's Formula
Instead of computing traces, add Gaussian noise $\tilde{\mathbf{x}} = \mathbf{x} + \sigma \boldsymbol{\epsilon}$ ($\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, I)$). Vincent (2011) proved that matching $\mathbf{s}_\theta(\tilde{\mathbf{x}})$ to the marginal score $\nabla_{\tilde{\mathbf{x}}} \log q_\sigma(\tilde{\mathbf{x}})$ is **identical** (up to a constant independent of $\theta$) to matching the **conditional** score $\nabla_{\tilde{\mathbf{x}}} \log q_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}) = -\frac{\tilde{\mathbf{x}} - \mathbf{x}}{\sigma^2} = -\frac{\boldsymbol{\epsilon}}{\sigma}$!

$$
J_{\text{DSM}}(\theta) = \frac{1}{2}\mathbb{E}_{\mathbf{x} \sim p,\, \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, I)}\left[\left\|\mathbf{s}_\theta(\mathbf{x} + \sigma\boldsymbol{\epsilon}) + \frac{\boldsymbol{\epsilon}}{\sigma}\right\|_2^2\right]
$$

**Tweedie's Formula:** Differentiating $q_\sigma(\tilde{\mathbf{x}}) = \int p(\mathbf{x}) \mathcal{N}(\tilde{\mathbf{x}}; \mathbf{x}, \sigma^2 I)\, d\mathbf{x}$ w.r.t. $\tilde{\mathbf{x}}$ proves that the MMSE denoiser equals:

$$
\mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2 \nabla_{\tilde{\mathbf{x}}} \log q_\sigma(\tilde{\mathbf{x}})
$$

### 2.3 Unifying Diffusion (DDPM) & Score-Based SDEs (Song et al., 2021)
Why did single-noise-level DSM fail in low-density regions? Because in empty space far from the data manifold, scores are poorly estimated!
**Multi-Scale Noise (NCSN / DDPM / Score SDE):**
- Perturb data across a continuum of noise levels $t \in [0, T]$ via a forward Stochastic Differential Equation (SDE):
  $$d\mathbf{x} = \mathbf{f}(\mathbf{x}, t)\, dt + g(t)\, d\mathbf{w}$$
- **Anderson's Reverse-Time SDE (1982):** Reversing time from pure noise $\mathbf{x}(T) \sim \mathcal{N}(\mathbf{0}, I)$ back to data $\mathbf{x}(0)$ follows:
  $$d\mathbf{x} = \Big[\mathbf{f}(\mathbf{x}, t) - g(t)^2 \nabla_{\mathbf{x}} \log p_t(\mathbf{x})\Big] dt + g(t)\, d\bar{\mathbf{w}}$$
- **Probability Flow ODE (Deterministic):** Removing the stochastic noise term gives an exact deterministic ODE $\frac{d\mathbf{x}}{dt} = \mathbf{f}(\mathbf{x}, t) - \frac{1}{2}g(t)^2 \nabla_{\mathbf{x}} \log p_t(\mathbf{x})$ with the **exact same marginals** $p_t(\mathbf{x})$—enabling fast 10–25 step **DDIM / DPM-Solver** sampling and exact log-likelihood evaluation!

---

## 3. Worked Numericals

### Numerical 1: Score Function & Hyvärinen ISM Loss on $\mathcal{N}(0, \sigma^2)$
For a 1D Gaussian model $E_\theta(x) = \frac{x^2}{2 v}$, we have $s_\theta(x) = -x / v$ and $s_\theta'(x) = -1 / v$.
Expectation under true data $x \sim \mathcal{N}(0, \sigma^2)$ ($\mathbb{E}[x^2] = \sigma^2$):

$$
J_{\text{ISM}}(v) = \mathbb{E}\left[-\frac{1}{v} + \frac{x^2}{2 v^2}\right] = -\frac{1}{v} + \frac{\sigma^2}{2 v^2}
$$

Set $\frac{dJ_{\text{ISM}}}{dv} = \frac{1}{v^2} - \frac{\sigma^2}{v^3} = 0 \implies v^* = \boldsymbol{\sigma^2}$! Score Matching recovers the exact true variance without ever computing $Z = \sqrt{2\pi v}$!

### Numerical 2: Tweedie's Formula Denoising Step
A noisy pixel is observed at $\tilde{x} = 2.0$ after adding noise $\sigma = 0.5$ ($\sigma^2 = 0.25$). The score network predicts $s_\theta(2.0) = -3.0$. What is the MMSE denoised estimate $\hat{x} = \mathbb{E}[x \mid \tilde{x}]$?

**Solution:**
$$\hat{x} = \tilde{x} + \sigma^2 s_\theta(\tilde{x}) = 2.0 + 0.25(-3.0) = 2.0 - 0.75 = \mathbf{1.25}$$

---

## 4. Common Pitfalls & Summary Checklist

- **Pitfall 1 — Naive Langevin Mixing Failure in Multimodal Densities:** If two modes are separated by a wide low-density valley, Langevin dynamics at a single small noise level takes exponential time to cross between modes; **annealed noise schedules** ($\sigma_1 > \sigma_2 > \dots > \sigma_L$) bridge the modes!
- **Checklist:** [ ] Derive Hyvärinen's ISM identity via integration by parts; [ ] Connect DSM, Tweedie's formula, and Reverse SDEs; [ ] Run [mod04_ebm_score_pytorch.py](mod04_ebm_score_pytorch.py).
