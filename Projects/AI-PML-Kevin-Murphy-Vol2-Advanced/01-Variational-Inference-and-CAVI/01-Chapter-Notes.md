# Module 01: Variational Inference (Mean-Field, CAVI, SVI, BBVI) and Laplace Approximation

| Attribute | Details |
| :--- | :--- |
| **Module** | [Vol. 2 Index](../README.md) |
| **Book Chapters** | Kevin P. Murphy, *Probabilistic Machine Learning: Advanced Topics* (Vol. 2, MIT Press, 2023), Part II (Ch. 10) |
| **Prerequisites** | [PML Vol. 1](../../AI-PML-Kevin-Murphy-Vol1-Introduction/README.md), [Information Theory](../../AI-Information-Theory-Cover-and-Thomas/README.md) |
| **Companion Lab** | [mod01_vi_pytorch.py](mod01_vi_pytorch.py) |
| **Quiz & Solutions** | [02-Quiz-and-Solutions.md](02-Quiz-and-Solutions.md) |
| **Key Concepts** | ELBO, Reverse KL (Zero-Forcing), Mean-Field CAVI, Score vs. Pathwise BBVI, Natural Gradient SVI, Laplace Approximation |

---

## 1. Chapter Overview & Visual Architecture

In Bayesian models with high-dimensional latent variables, exact posterior inference requires evaluating an intractable normalizing integral $p(\mathbf{x}) = \int p(\mathbf{x}, \mathbf{z})\, d\mathbf{z}$. Variational Inference (VI) converts this integration problem into deterministic optimization over a tractable family $\mathcal{Q}$, while the Laplace approximation fits a local Gaussian around the MAP mode using the Hessian. Together, these methods form the computational backbone for scalable Bayesian deep learning, VAEs (Module 03), and variational RL (Module 06).

```mermaid
flowchart LR
    Post["Intractable Posterior p(z given x)"] --> Choice{"Approximation Strategy"}
    Choice -->|"Global Optimization"| Q["Variational Family q_phi(z)"]
    Choice -->|"Local Curvature at MAP"| Lap["Laplace Gaussian N(theta_MAP, H^-1)"]
    Q -->|"Closed-form Conjugate"| CAVI["CAVI / Natural Gradient SVI"]
    Q -->|"Non-conjugate"| BBVI["BBVI (REINFORCE or Reparameterization)"]
```

---

## 2. Beginner Intuition ("Why This Exists")

In Bayesian models with high-dimensional latent variables $\mathbf{z} \in \mathbb{R}^M$ (topic models, Bayesian neural nets, VAEs), the exact posterior $p(\mathbf{z} \mid \mathbf{x}) = \frac{p(\mathbf{x}, \mathbf{z})}{\int p(\mathbf{x}, \mathbf{z})\, d\mathbf{z}}$ is **intractable** because of the normalizing integral $p(\mathbf{x})$.

**Variational Inference (VI)** turns intractable integration into scalable **optimization**:
1. Choose a tractable family of distributions $\mathcal{Q}$ (e.g., factorized Gaussians $q_\phi(\mathbf{z})$).
2. Find $q^* \in \mathcal{Q}$ minimizing $D_{\text{KL}}\big(q_\phi(\mathbf{z}) \Vert p(\mathbf{z} \mid \mathbf{x})\big)$—which is equivalent to **maximizing the ELBO**.

Unlike MCMC (Module 02, which is asymptotically exact but slow to diagnose convergence), VI is deterministic, scales to billions of tokens via mini-batches (**Stochastic Variational Inference / SVI**), and integrates directly with automatic differentiation (**Black-Box VI**).

---

## 3. Core Mathematics & Derivations

### 3.1 Forward KL vs. Reverse KL (Why VI Minimizes Reverse KL)

We cannot compute $D_{\text{KL}}(p(\mathbf{z}\mid\mathbf{x}) \Vert q(\mathbf{z}))$ (**Forward KL**) because taking expectations under the true posterior $p(\mathbf{z}\mid\mathbf{x})$ is the very integral we cannot solve. Instead, VI minimizes **Reverse KL** $D_{\text{KL}}(q(\mathbf{z}) \Vert p(\mathbf{z}\mid\mathbf{x}))$:

$$
\log p(\mathbf{x}) = \underbrace{\mathbb{E}_{q(\mathbf{z})}\left[\log \frac{p(\mathbf{x}, \mathbf{z})}{q(\mathbf{z})}\right]}_{\text{ELBO}(q)} + D_{\text{KL}}\big(q(\mathbf{z}) \Vert p(\mathbf{z} \mid \mathbf{x})\big)
$$

Since $\log p(\mathbf{x})$ is constant in $q$, maximizing $\text{ELBO}(q)$ minimizes $D_{\text{KL}}(q \Vert p(\mathbf{z} \mid \mathbf{x}))$.
- **Mode-Seeking Behavior:** Reverse KL forces $q(\mathbf{z}) \to 0$ wherever $p(\mathbf{z} \mid \mathbf{x}) \approx 0$ (**zero-forcing**), causing a unimodal $q$ to lock onto a single mode of a multimodal posterior.

### 3.2 Complete Derivation of Coordinate Ascent VI (CAVI)

Under the **Mean-Field** assumption $q(\mathbf{z}) = \prod_{j=1}^M q_j(z_j)$ with $\mathbf{z} \in \mathbb{R}^M$, isolate all terms in the ELBO that depend on factor $q_j$:

$$
\begin{aligned}
\text{ELBO}(q) &= \int \left(\prod_k q_k(z_k)\right) \log p(\mathbf{x}, \mathbf{z})\, d\mathbf{z} - \sum_{k=1}^M \int q_k(z_k) \log q_k(z_k)\, dz_k \\
&= \int q_j(z_j) \underbrace{\mathbb{E}_{q_{-j}}\big[\log p(\mathbf{x}, \mathbf{z})\big]}_{\triangleq \log \tilde{p}_j(z_j)} dz_j - \int q_j(z_j) \log q_j(z_j)\, dz_j + \text{const}(q_{-j}) \\
&= -D_{\text{KL}}\big(q_j(z_j) \Vert \tilde{p}_j(z_j)/Z_j\big) + \text{const}
\end{aligned}
$$

Maximizing over $q_j$ sets $D_{\text{KL}} = 0$, giving the **CAVI Update**:

$$
\log q_j^*(z_j) = \mathbb{E}_{q_{-j}}\big[\log p(\mathbf{x}, \mathbf{z})\big] + \text{const} = \mathbb{E}_{q_{-j}}\big[\log p(z_j \mid \mathbf{z}_{-j}, \mathbf{x})\big] + \text{const}
$$

### 3.3 Proof: Mean-Field VI Underestimates Marginal Variance

Let the true posterior be a correlated 2D Gaussian $\mathbf{z} \sim \mathcal{N}(\mathbf{\mu}, \Sigma)$ with mean $\mathbf{\mu} \in \mathbb{R}^2$, covariance $\Sigma \in \mathbb{R}^{2 \times 2}$, and precision $\Lambda = \Sigma^{-1} = \begin{bmatrix} \Lambda_{11} & \Lambda_{12} \\ \Lambda_{12} & \Lambda_{22} \end{bmatrix}$. Applying the CAVI update to $q(z_1)q(z_2)$:

$$
\log q_1^*(z_1) = -\frac{1}{2}\Lambda_{11}(z_1 - \mu_1)^2 + \text{linear}(z_1) + \text{const} \implies \text{Var}_{q_1^*}(z_1) = \Lambda_{11}^{-1}
$$

By the Schur complement formula for $\Sigma = \Lambda^{-1}$:

$$
\Sigma_{11} = \left(\Lambda_{11} - \frac{\Lambda_{12}^2}{\Lambda_{22}}\right)^{-1} > \Lambda_{11}^{-1} \quad (\text{whenever } \Lambda_{12} \neq 0)
$$

Thus Mean-Field VI captures the narrower **conditional variance** $\Lambda_{11}^{-1}$ rather than the wider **marginal variance** $\Sigma_{11}$.

### 3.4 Black-Box VI (BBVI): Score-Function vs. Pathwise Gradients

When $\mathbb{E}_{q_\phi}[f(\mathbf{z})]$ has no closed form (with variational parameters $\phi \in \mathbb{R}^P$ and batch latent samples $\mathbf{Z} \in \mathbb{R}^{B \times M}$):
1. **Score-Function (REINFORCE / Log-Derivative Trick):**

$$
\nabla_\phi \mathbb{E}_{q_\phi}[f(\mathbf{z})] = \mathbb{E}_{q_\phi(\mathbf{z})}\big[f(\mathbf{z}) \nabla_\phi \log q_\phi(\mathbf{z})\big]
$$

   Works for *discrete* and non-differentiable $f(\mathbf{z})$, but suffers high variance (requires Rao-Blackwellization and control variates).
2. **Pathwise (Reparameterization) Estimator:** Write $\mathbf{z} = g_\phi(\mathbf{\epsilon})$ for $\mathbf{\epsilon} \sim p(\mathbf{\epsilon})$ ($\mathbf{\epsilon} \in \mathbb{R}^{B \times M}$):

$$
\nabla_\phi \mathbb{E}_{q_\phi}[f(\mathbf{z})] = \mathbb{E}_{p(\mathbf{\epsilon})}\big[\nabla_{\mathbf{z}} f(g_\phi(\mathbf{\epsilon})) \, \nabla_\phi g_\phi(\mathbf{\epsilon})\big]
$$

   Dramatically lower variance because it uses $\nabla_{\mathbf{z}} f(\mathbf{z})$.

### 3.5 Laplace Approximation & Natural Gradient VI (SVI)

- **Laplace Approximation:** Second-order Taylor expansion around $\hat{\mathbf{\theta}}_{\text{MAP}} \in \mathbb{R}^D$ gives $q(\mathbf{\theta}) = \mathcal{N}(\hat{\mathbf{\theta}}_{\text{MAP}}, H^{-1})$ where $H = -\nabla^2 \log p(\mathcal{D}, \mathbf{\theta})|_{\hat{\mathbf{\theta}}_{\text{MAP}}} \in \mathbb{R}^{D \times D}$ (used in **Laplace Redux** for post-hoc Bayesian Deep Learning).
- **Stochastic VI (Hoffman et al., 2013):** Takes **natural gradient** steps on the ELBO in conjugate exponential family models using mini-batches—yielding simple weighted updates toward each mini-batch's CAVI target.

### 3.6 Worked Numericals

**Numerical 1 — Mean-Field Variance Underestimation:** A 2D Gaussian posterior has $\Sigma = \begin{bmatrix} 2.0 & 1.2 \\ 1.2 & 2.0 \end{bmatrix}$. Compute $\Sigma_{11}$ vs. the Mean-Field VI variance $\text{Var}_{q_1^*}(z_1)$.
1. $\det(\Sigma) = 4.0 - 1.44 = 2.56$.
2. $\Lambda = \Sigma^{-1} = \frac{1}{2.56}\begin{bmatrix} 2.0 & -1.2 \\ -1.2 & 2.0 \end{bmatrix}$, so $\Lambda_{11} = \frac{2.0}{2.56}$.
3. Mean-Field variance: $\Lambda_{11}^{-1} = \frac{2.56}{2.0} = \mathbf{1.28}$ (vs. true marginal variance $\Sigma_{11} = \mathbf{2.00}$—a $36\%$ underestimation).

**Numerical 2 — Laplace Approximation of a Logistic Posterior:** Suppose 1D log-posterior is $\log p(\theta \mid \mathcal{D}) = -\frac{\theta^2}{2\tau^2} + y \ln \sigma(\theta) + (1 - y)\ln(1 - \sigma(\theta)) + c$. At $\hat{\theta}_{\text{MAP}} = 0$ (with $\tau^2 = 1$):

$$
-\frac{d^2}{d\theta^2}\log p = \frac{1}{\tau^2} + \sigma(\hat{\theta})(1 - \sigma(\hat{\theta})) = 1 + 0.25 = 1.25 \implies \sigma_{\text{Laplace}}^2 = \frac{1}{1.25} = \mathbf{0.80}
$$

---

## 4. Algorithms, Failure Modes & Edge Cases

### CAVI Algorithm
1. Initialize variational factors $\{q_j(z_j)\}_{j=1}^M$.
2. Loop until $\Delta \text{ELBO} < \epsilon$:
   - For $j = 1, \dots, M$: set $\log q_j(z_j) \leftarrow \mathbb{E}_{q_{-j}}[\log p(\mathbf{x}, \mathbf{z})] + \text{const}$ and normalize.
   - Recompute $\text{ELBO}(q)$.

### Failure Modes & Numerical Caveats
- **Local Optima in CAVI:** CAVI only guarantees convergence to a *local* maximum of the ELBO; always run multiple random initializations.
- **Severe Variance Underestimation:** Under strong posterior correlation ($\Lambda_{12} \neq 0$), Mean-Field VI produces overconfident uncertainty estimates; use full-covariance Gaussians or Normalizing Flow posteriors (Module 03) when calibrated uncertainty is critical.
- **Laplace Non-PSD Hessian:** Away from an exact local mode or in overparameterized neural nets, $H$ can be indefinite or $O(D^2)$ to store; use the Generalized Gauss-Newton (GGN) / K-FAC approximation to guarantee positive semi-definiteness.

---

## 5. Lab & Companion Walkthrough

- **PyTorch Lab ([mod01_vi_pytorch.py](mod01_vi_pytorch.py)):**
  - `verify_mean_field_gaussian()` numerically verifies that the Mean-Field CAVI precision inverse $\Lambda_{11}^{-1} = 0.36$ underestimates the true marginal variance $\Sigma_{11} = 1.0$ for a correlated 2D Gaussian ($\rho = 0.8$).
  - `verify_laplace_1d()` optimizes a 1D log-posterior via SGD to find $\hat{\theta}_{\text{MAP}} = 2.4$ and verifies the Laplace Hessian curvature.
- **Quiz & Solutions ([02-Quiz-and-Solutions.md](02-Quiz-and-Solutions.md)):** Tests Mean-Field variance underestimation, Reverse vs. Forward KL zero-forcing, Score vs. Pathwise BBVI variance, and Laplace approximation mechanics.

---

## 6. Summary, Key Takeaways & Navigation

- **Optimization over Integration:** Maximizing the ELBO is equivalent to minimizing Reverse KL $D_{\text{KL}}(q \Vert p(\mathbf{z} \mid \mathbf{x}))$.
- **Zero-Forcing & Underestimation:** Reverse KL is mode-seeking, and Mean-Field factorization captures conditional precision $\Lambda_{jj}^{-1}$ rather than marginal variance $\Sigma_{jj}$.
- **Scalable Gradients:** Pathwise (reparameterization) gradients beat REINFORCE in variance whenever $f(\mathbf{z})$ is differentiable; Laplace uses local MAP curvature $H^{-1}$ for fast post-hoc uncertainty.

← [Module Index](../README.md) | [Next: Module 02 — MCMC, HMC & NUTS](../02-MCMC-Metropolis-HMC-and-NUTS/01-Chapter-Notes.md) →
