# Module 03: Normalizing Flows, Coupling Layers (RealNVP), VAEs, and IWAE

| Attribute | Details |
| :--- | :--- |
| **Module** | [Vol. 2 Index](../README.md) |
| **Book Chapters** | Kevin P. Murphy, *Probabilistic Machine Learning: Advanced Topics* (Vol. 2, MIT Press, 2023), Part III (Ch. 21, 23) |
| **Prerequisites** | [Module 01: VI & Laplace](../01-Variational-Inference-and-CAVI/01-Chapter-Notes.md), [Stat 110 Probability](../../AI-Probability-Blitzstein-Hwang-Stat110/README.md) |
| **Companion Lab** | [mod03_flows_vae_pytorch.py](mod03_flows_vae_pytorch.py) |
| **Quiz & Solutions** | [02-Quiz-and-Solutions.md](02-Quiz-and-Solutions.md) |
| **Key Concepts** | Change of Variables, Affine Coupling (RealNVP), Triangular Jacobian, Neural ODEs & Flow Matching, IWAE Tighter Bound |

---

## 1. Chapter Overview & Visual Architecture

Deep generative models face a fundamental trade-off between **exact likelihood evaluation** and **expressive latent representations**. Normalizing Flows construct invertible bijections with $O(D)$ Jacobian determinants so exact densities can be evaluated and sampled in one pass, while Importance Weighted Autoencoders (IWAE) tighten the VAE ELBO monotonically toward $\log p_\theta(\mathbf{x})$ using multi-sample importance weighting.

```mermaid
flowchart LR
    Z0["Base Density z_0 ~ N(0, I_D)"] -->|"f_1 (Coupling)"| Z1["z_1"]
    Z1 -->|"f_2 ... f_K"| X["Data x = z_K"]
    X -->|"Inverse f_K^-1 ... f_1^-1"| LogP["Exact log p(x) = log p_0(z_0) - sum log det J_k"]
```

---

## 2. Beginner Intuition ("Why This Exists")

How do we build deep generative models with **exact** likelihoods (unlike GANs) and **rich, multimodal** posteriors (unlike standard mean-field VAEs)?
1. **Normalizing Flows (Ch. 23):** Start with a simple base density $\mathbf{z}_0 \sim \mathcal{N}(\mathbf{0}, I_D)$ and push it through $K$ invertible, differentiable transformations $\mathbf{x} = f_K \circ \dots \circ f_1(\mathbf{z}_0)$ whose Jacobian determinants cost only $O(D)$ instead of $O(D^3)$.
2. **VAEs & Tighter Bounds (Ch. 21):** Upgrade standard 1-sample ELBO using **Importance Weighted Autoencoders (IWAE)** and **Flow-based Posteriors** ($q_\phi(\mathbf{z} \mid \mathbf{x})$ warped by a Normalizing Flow).

---

## 3. Core Mathematics & Derivations

### 3.1 Chained Change-of-Variables Formula for Normalizing Flows

Let $\mathbf{z}_0 \sim p_0(\mathbf{z}_0)$ ($\mathbf{z}_0 \in \mathbb{R}^{B \times D}$) and $\mathbf{z}_k = f_k(\mathbf{z}_{k-1}) \in \mathbb{R}^{B \times D}$ for $k = 1, \dots, K$, with $\mathbf{x} = \mathbf{z}_K$. By the inverse function theorem and $\det(AB) = \det(A)\det(B)$:

$$
\log p(\mathbf{x}) = \log p_0\big(f_1^{-1} \circ \dots \circ f_K^{-1}(\mathbf{x})\big) - \sum_{k=1}^K \log \left|\det \frac{\partial f_k(\mathbf{z}_{k-1})}{\partial \mathbf{z}_{k-1}}\right|
$$

**The $O(D^3)$ Bottleneck:** Computing $\det J$ for a general $D \times D$ Jacobian matrix $J \in \mathbb{R}^{D \times D}$ costs $O(D^3)$—prohibitive for images ($D = 3072+$).

### 3.2 Affine Coupling Layers (NICE / RealNVP, Dinh et al., 2017)

Partition $\mathbf{x} \in \mathbb{R}^D$ into $\mathbf{x}_{1:d} \in \mathbb{R}^d$ and $\mathbf{x}_{d+1:D} \in \mathbb{R}^{D-d}$, and let $s, t: \mathbb{R}^d \to \mathbb{R}^{D-d}$ be *arbitrary* deep neural networks:

$$
\mathbf{y}_{1:d} = \mathbf{x}_{1:d}, \qquad \mathbf{y}_{d+1:D} = \mathbf{x}_{d+1:D} \odot \exp\big(s(\mathbf{x}_{1:d})\big) + t(\mathbf{x}_{1:d})
$$

**Exact Inverse ($O(D)$ + 1 forward pass of $s, t$):**

$$
\mathbf{x}_{1:d} = \mathbf{y}_{1:d}, \qquad \mathbf{x}_{d+1:D} = \big(\mathbf{y}_{d+1:D} - t(\mathbf{y}_{1:d})\big) \odot \exp\big(-s(\mathbf{y}_{1:d})\big)
$$

**Exact Triangular Jacobian ($O(D)$ Log-Det):**

$$
J = \frac{\partial \mathbf{y}}{\partial \mathbf{x}} = \begin{bmatrix} I_d & \mathbf{0} \\ \frac{\partial \mathbf{y}_{d+1:D}}{\partial \mathbf{x}_{1:d}} & \text{diag}\big(\exp(s(\mathbf{x}_{1:d}))\big) \end{bmatrix} \in \mathbb{R}^{D \times D}
$$

Because $J$ is **block lower-triangular**, its determinant is the product of its diagonal entries, completely ignoring the complex off-diagonal block $\frac{\partial \mathbf{y}_{d+1:D}}{\partial \mathbf{x}_{1:d}}$:

$$
\log \left|\det J\right| = \sum_{j=1}^{D-d} s(\mathbf{x}_{1:d})_j
$$

*(Note: Alternating which half is frozen across layers—or using $1 \times 1$ invertible convolutions in **Glow**—ensures every coordinate transforms.)*

### 3.3 Continuous Normalizing Flows (Neural ODEs & Flow Matching)

Let $\frac{d\mathbf{z}(t)}{dt} = \mathbf{v}_\theta(\mathbf{z}(t), t)$ for $t \in [0, 1]$ with velocity field $\mathbf{v}_\theta: \mathbb{R}^D \times [0,1] \to \mathbb{R}^D$. By the **Instantaneous Change of Variables Theorem** (Chen et al., 2018):

$$
\frac{d}{dt}\log p\big(\mathbf{z}(t)\big) = -\text{tr}\left(\frac{\partial \mathbf{v}_\theta(\mathbf{z}(t), t)}{\partial \mathbf{z}(t)}\right)
$$

This replaces the determinant $O(D^3)$ with **trace** $O(D)$ (estimated in $O(1)$ via Hutchinson's trace estimator $\mathbb{E}_{\mathbf{\epsilon}}[\mathbf{\epsilon}^T J \mathbf{\epsilon}]$). Today, **Flow Matching / Rectified Flow** trains $\mathbf{v}_\theta(\mathbf{z}_t, t)$ directly via regression on linear paths $\mathbf{z}_t = (1-t)\mathbf{z}_0 + t\mathbf{x}_1$ (powering Stable Diffusion 3 and Flux).

### 3.4 Importance Weighted Autoencoders (IWAE, Burda et al., 2016)

Draw $K$ i.i.d. samples $\mathbf{z}_1, \dots, \mathbf{z}_K \sim q_\phi(\mathbf{z} \mid \mathbf{x})$ ($\mathbf{Z} \in \mathbb{R}^{B \times K \times M}$) and define importance weights $w_k = \frac{p_\theta(\mathbf{x}, \mathbf{z}_k)}{q_\phi(\mathbf{z}_k \mid \mathbf{x})}$:

$$
\mathcal{L}_K(\mathbf{x}) = \mathbb{E}_{\mathbf{z}_{1:K} \sim q_\phi}\left[\log \left(\frac{1}{K}\sum_{k=1}^K w_k\right)\right]
$$

By Jensen's inequality and the strong law of large numbers:

$$
\text{ELBO}(\mathbf{x}) = \mathcal{L}_1(\mathbf{x}) \le \mathcal{L}_2(\mathbf{x}) \le \dots \le \mathcal{L}_K(\mathbf{x}) \le \log p_\theta(\mathbf{x})
$$

converging monotonically to the exact $\log p_\theta(\mathbf{x})$ as $K \to \infty$.

### 3.5 Worked Numericals

**Numerical 1 — RealNVP Forward, Log-Det & Inverse:** Let $D = 2, d = 1$, $s(x_1) = 0.5 x_1$, $t(x_1) = 2 x_1$, and base prior $\mathbf{z} = \mathbf{x} \sim \mathcal{N}(\mathbf{0}, I_2)$. Compute $\mathbf{y}$ for $\mathbf{x} = [2.0, 1.0]^T$ and compute $\log p_Y(\mathbf{y})$.
1. Forward: $y_1 = 2.0$, $s(2) = 1.0$, $t(2) = 4.0 \implies y_2 = 1.0 \cdot e^{1.0} + 4.0 \approx 6.7183$.
2. Jacobian log-det: $\log|\det J| = s(2.0) = 1.0$.
3. Base log-density: $\log p_0(\mathbf{x}) = -\ln(2\pi) - \frac{1}{2}(2^2 + 1^2) = -1.8379 - 2.5 = -4.3379$.
4. Target log-density: $\log p_Y(\mathbf{y}) = \log p_0(\mathbf{x}) - \log|\det J| = -4.3379 - 1.0 = \mathbf{-5.3379}$.

---

## 4. Algorithms, Failure Modes & Edge Cases

### RealNVP Training Step
1. Given mini-batch $\mathbf{x} \in \mathbb{R}^{B \times D}$, initialize $\mathbf{z} = \mathbf{x}$ and $\text{logdet} = \mathbf{0} \in \mathbb{R}^B$.
2. For $k = K, \dots, 1$: apply inverse coupling layer $f_k^{-1}(\mathbf{z})$ and accumulate $-\sum_j s_k(\mathbf{z}_{1:d})_j$ into $\text{logdet}$.
3. Maximize $\frac{1}{B}\sum_{b=1}^B \big[\log p_0(\mathbf{z}^{(b)}) + \text{logdet}^{(b)}\big]$.

### Failure Modes & Numerical Caveats
- **Architectural Constraint of Discrete Flows:** Discrete Normalizing Flows require latent dimension $\dim(\mathbf{z}) \equiv \dim(\mathbf{x})$, so they cannot compress high-dimensional data onto a lower-dimensional manifold like VAEs/Autoencoders.
- **Scale Explosion in $\exp(s(\mathbf{x}_{1:d}))$:** Unbounded outputs from $s(\cdot)$ cause `exp(s)` to overflow to `inf` or underflow to `0` (breaking invertibility); apply `tanh` scaling (e.g., $\alpha \tanh(s(\cdot))$) to bound log-scales.
- **IWAE Encoder Signal-to-Noise Degradation:** As $K$ grows in IWAE, the encoder gradient SNR scales as $O(1/\sqrt{K})$ unless using Doubly Reparameterized Gradient (DReG) estimators.

---

## 5. Lab & Companion Walkthrough

- **PyTorch Lab ([mod03_flows_vae_pytorch.py](mod03_flows_vae_pytorch.py)):**
  - `verify_realnvp_coupling()` builds a RealNVP affine coupling layer with MLP $s, t$ networks, verifies exact round-trip invertibility $f^{-1}(f(\mathbf{x})) = \mathbf{x}$, and checks that the analytical log-det $\sum s(\mathbf{x}_{1:d})$ matches `torch.linalg.slogdet` of the full autograd Jacobian.
- **Quiz & Solutions ([02-Quiz-and-Solutions.md](02-Quiz-and-Solutions.md)):** Tests why $s$ and $t$ need not be invertible, RealNVP log-det calculations, IWAE monotonicity, and Flow Matching vs. Hutchinson trace estimation.

---

## 6. Summary, Key Takeaways & Navigation

- **Exact Likelihoods via Triangular Jacobians:** Affine coupling layers give $O(D)$ inversion and $O(D)$ log-det without restricting $s$ and $t$ to be invertible.
- **Continuous-Time Flows:** Neural ODEs and Flow Matching replace determinants with divergence traces $\text{tr}(\nabla \mathbf{v}_\theta)$.
- **Tighter Variational Bounds:** IWAE bridges the gap between the 1-sample ELBO and exact $\log p_\theta(\mathbf{x})$ as $K \to \infty$.

← [Previous: Module 02 — MCMC, HMC & NUTS](../02-MCMC-Metropolis-HMC-and-NUTS/01-Chapter-Notes.md) | [Module Index](../README.md) | [Next: Module 04 — EBMs, Score Matching & Diffusion](../04-EBMs-Score-Matching-and-Diffusion/01-Chapter-Notes.md) →
