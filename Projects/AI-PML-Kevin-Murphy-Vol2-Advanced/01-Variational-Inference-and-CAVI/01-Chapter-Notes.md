# Module 01: Variational Inference (Mean-Field, CAVI, SVI, BBVI) and Laplace Approximation

> **Book:** Kevin P. Murphy, *Probabilistic Machine Learning: Advanced Topics* (Vol. 2, MIT Press, 2023), Part II (Inference: Ch. 10)  
> **Companion Lab:** [mod01_vi_pytorch.py](mod01_vi_pytorch.py)

---

## 1. Intuition & Engineering Motivation

In Bayesian models with high-dimensional latent variables $\mathbf{z}$ (topic models, Bayesian neural nets, VAEs), the exact posterior $p(\mathbf{z} \mid \mathbf{x}) = \frac{p(\mathbf{x}, \mathbf{z})}{\int p(\mathbf{x}, \mathbf{z})\, d\mathbf{z}}$ is **intractable** because of the normalizing integral $p(\mathbf{x})$.
**Variational Inference (VI)** turns intractable integration into scalable **optimization**:
1. Choose a tractable family of distributions $\mathcal{Q}$ (e.g., factorized Gaussians $q_\phi(\mathbf{z})$).
2. Find $q^* \in \mathcal{Q}$ minimizing $D_{\text{KL}}\big(q_\phi(\mathbf{z}) \,\|\, p(\mathbf{z} \mid \mathbf{x})\big)$—which is equivalent to **maximizing the ELBO**!

Unlike MCMC (which is asymptotically exact but slow to diagnose convergence), VI is deterministic, scales to billions of tokens via mini-batches (**Stochastic Variational Inference / SVI**), and integrates directly with automatic differentiation (**Black-Box VI**).

---

## 2. Rigorous Mathematical Formulations & Complete Derivations

### 2.1 Forward KL vs. Reverse KL (Why VI Minimizes Reverse KL)
We cannot compute $D_{\text{KL}}(p(\mathbf{z}\mid\mathbf{x}) \| q(\mathbf{z}))$ (**Forward KL**) because taking expectations under the true posterior $p(\mathbf{z}\mid\mathbf{x})$ is the very integral we cannot solve!
Instead, VI minimizes **Reverse KL** $D_{\text{KL}}(q(\mathbf{z}) \| p(\mathbf{z}\mid\mathbf{x}))$:

$$
\log p(\mathbf{x}) = \underbrace{\mathbb{E}_{q(\mathbf{z})}\left[\log \frac{p(\mathbf{x}, \mathbf{z})}{q(\mathbf{z})}\right]}_{\text{ELBO}(q)} + D_{\text{KL}}\big(q(\mathbf{z}) \,\|\, p(\mathbf{z} \mid \mathbf{x})\big)
$$

Since $\log p(\mathbf{x})$ is constant in $q$, maximizing $\text{ELBO}(q)$ minimizes $D_{\text{KL}}(q \| p(\mathbf{z} \mid \mathbf{x}))$!
- **Mode-Seeking Behavior:** Reverse KL forces $q(\mathbf{z}) \to 0$ wherever $p(\mathbf{z} \mid \mathbf{x}) \approx 0$ (**zero-forcing**), causing a unimodal $q$ to lock onto a single mode of a multimodal posterior.

### 2.2 Complete Derivation of Coordinate Ascent VI (CAVI)
Under the **Mean-Field** assumption $q(\mathbf{z}) = \prod_{j=1}^M q_j(z_j)$, isolate all terms in the ELBO that depend on factor $q_j$:

$$
\begin{aligned}
\text{ELBO}(q) &= \int \left(\prod_k q_k(z_k)\right) \log p(\mathbf{x}, \mathbf{z})\, d\mathbf{z} - \sum_{k=1}^M \int q_k(z_k) \log q_k(z_k)\, dz_k \\
&= \int q_j(z_j) \underbrace{\mathbb{E}_{q_{-j}}\big[\log p(\mathbf{x}, \mathbf{z})\big]}_{\triangleq \log \tilde{p}_j(z_j)} dz_j - \int q_j(z_j) \log q_j(z_j)\, dz_j + \text{const}(q_{-j}) \\
&= -D_{\text{KL}}\big(q_j(z_j) \,\|\, \tilde{p}_j(z_j)/Z_j\big) + \text{const}
\end{aligned}
$$

Maximizing over $q_j$ sets $D_{\text{KL}} = 0$, giving the **CAVI Update**:

$$
\log q_j^*(z_j) = \mathbb{E}_{q_{-j}}\big[\log p(\mathbf{x}, \mathbf{z})\big] + \text{const} = \mathbb{E}_{q_{-j}}\big[\log p(z_j \mid \mathbf{z}_{-j}, \mathbf{x})\big] + \text{const}
$$

### 2.3 Proof: Mean-Field VI Underestimates Marginal Variance
Let the true posterior be a correlated 2D Gaussian $\mathbf{z} \sim \mathcal{N}(\boldsymbol{\mu}, \Sigma)$ with precision $\Lambda = \Sigma^{-1} = \begin{bmatrix} \Lambda_{11} & \Lambda_{12} \\ \Lambda_{12} & \Lambda_{22} \end{bmatrix}$. Applying the CAVI update to $q(z_1)q(z_2)$:
$$\log q_1^*(z_1) = -\frac{1}{2}\Lambda_{11}(z_1 - \mu_1)^2 + \text{linear}(z_1) + \text{const} \implies \text{Var}_{q_1^*}(z_1) = \Lambda_{11}^{-1}$$
By the Schur complement formula for $\Sigma = \Lambda^{-1}$:

$$
\Sigma_{11} = \left(\Lambda_{11} - \frac{\Lambda_{12}^2}{\Lambda_{22}}\right)^{-1} > \Lambda_{11}^{-1} \quad (\text{whenever } \Lambda_{12} \neq 0)
$$

Thus Mean-Field VI captures the narrower **conditional variance** $\Lambda_{11}^{-1}$ rather than the wider **marginal variance** $\Sigma_{11}$!

### 2.4 Black-Box VI (BBVI): Score-Function vs. Pathwise Gradients
When $\mathbb{E}_{q_\phi}[f(\mathbf{z})]$ has no closed form:
1. **Score-Function (REINFORCE / Log-Derivative Trick):**
   $$\nabla_\phi \mathbb{E}_{q_\phi}[f(\mathbf{z})] = \mathbb{E}_{q_\phi(\mathbf{z})}\big[f(\mathbf{z}) \nabla_\phi \log q_\phi(\mathbf{z})\big]$$
   Works for *discrete* and non-differentiable $f(\mathbf{z})$, but suffers high variance (requires Rao-Blackwellization & control variates).
2. **Pathwise (Reparameterization) Estimator:** Write $\mathbf{z} = g_\phi(\boldsymbol{\epsilon})$ for $\boldsymbol{\epsilon} \sim p(\boldsymbol{\epsilon})$:
   $$\nabla_\phi \mathbb{E}_{q_\phi}[f(\mathbf{z})] = \mathbb{E}_{p(\boldsymbol{\epsilon})}\big[\nabla_{\mathbf{z}} f(g_\phi(\boldsymbol{\epsilon})) \, \nabla_\phi g_\phi(\boldsymbol{\epsilon})\big]$$
   Dramatically lower variance because it uses $\nabla_{\mathbf{z}} f(\mathbf{z})$!

### 2.5 Laplace Approximation & Natural Gradient VI (SVI)
- **Laplace Approximation:** Second-order Taylor expansion around $\hat{\boldsymbol{\theta}}_{\text{MAP}}$ gives $q(\boldsymbol{\theta}) = \mathcal{N}(\hat{\boldsymbol{\theta}}_{\text{MAP}}, H^{-1})$ where $H = -\nabla^2 \log p(\mathcal{D}, \boldsymbol{\theta})|_{\hat{\boldsymbol{\theta}}_{\text{MAP}}}$. (Used in **Laplace Redux** for post-hoc Bayesian Deep Learning!)
- **Stochastic VI (Hoffman et al., 2013):** Takes **natural gradient** steps on the ELBO in conjugate exponential family models using mini-batches—yielding simple weighted updates toward each mini-batch's CAVI target!

---

## 3. Worked Numericals

### Numerical 1: Mean-Field Variance Underestimation
A 2D Gaussian posterior has $\Sigma = \begin{bmatrix} 2.0 & 1.2 \\ 1.2 & 2.0 \end{bmatrix}$. Compute $\Sigma_{11}$ vs. the Mean-Field VI variance $\text{Var}_{q_1^*}(z_1)$.

**Solution:**
1. $\det(\Sigma) = 4.0 - 1.44 = 2.56$.
2. $\Lambda = \Sigma^{-1} = \frac{1}{2.56}\begin{bmatrix} 2.0 & -1.2 \\ -1.2 & 2.0 \end{bmatrix}$, so $\Lambda_{11} = \frac{2.0}{2.56}$.
3. Mean-Field variance: $\Lambda_{11}^{-1} = \frac{2.56}{2.0} = \mathbf{1.28}$ (vs. true marginal variance $\Sigma_{11} = \mathbf{2.00}$—a $36\%$ underestimation!).

### Numerical 2: Laplace Approximation of a Logistic Posterior
Suppose 1D log-posterior is $\log p(\theta \mid \mathcal{D}) = -\frac{\theta^2}{2\tau^2} + y \ln \sigma(\theta) + (1 - y)\ln(1 - \sigma(\theta)) + c$. At $\hat{\theta}_{\text{MAP}} = 0$ (with $\tau^2 = 1$), $-\frac{d^2}{d\theta^2}\log p = \frac{1}{\tau^2} + \sigma(\hat{\theta})(1 - \sigma(\hat{\theta})) = 1 + 0.25 = 1.25 \implies \sigma_{\text{Laplace}}^2 = \frac{1}{1.25} = \mathbf{0.80}$.

---

## 4. Common Pitfalls & Summary Checklist

- **Pitfall 1 — Local Optima in CAVI:** CAVI only guarantees convergence to a *local* maximum of the ELBO; run multiple random initializations!
- **Checklist:** [ ] Derive CAVI from the ELBO; [ ] Prove Mean-Field underestimates marginal variance; [ ] Run [mod01_vi_pytorch.py](mod01_vi_pytorch.py).
