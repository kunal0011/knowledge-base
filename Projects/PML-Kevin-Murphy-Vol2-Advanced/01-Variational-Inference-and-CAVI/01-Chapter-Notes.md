# Module 01: Variational Inference (Mean-Field, CAVI, BBVI) and Laplace Approximation

> **Book:** Kevin P. Murphy, *PML: Advanced Topics* (Vol. 2), Part II (Inference)  
> **Companion Lab:** [mod01_vi_pytorch.py](mod01_vi_pytorch.py)

---

## 1. Key Intuition (The Intractable Posterior Problem)

In Bayesian modeling, computing the exact posterior $p(\mathbf{z} \mid \mathbf{x}) = \frac{p(\mathbf{x}, \mathbf{z})}{\int p(\mathbf{x}, \mathbf{z})\, d\mathbf{z}}$ is almost always **intractable** because the marginal likelihood $p(\mathbf{x}) = \int p(\mathbf{x}, \mathbf{z})\, d\mathbf{z}$ requires integrating over high-dimensional latent variables $\mathbf{z}$.
**Variational Inference (VI)** converts integration into **optimization**: pick a tractable family $\mathcal{Q}$ (e.g., factorized Gaussians) and find $q^*(\mathbf{z}) \in \mathcal{Q}$ minimizing $D_{\text{KL}}\big(q(\mathbf{z}) \,\|\, p(\mathbf{z} \mid \mathbf{x})\big)$—which is equivalent to **maximizing the ELBO**!

---

## 2. Rigorous Mathematical Formulations & Derivations

### 2.1 Mean-Field VI & Coordinate Ascent Variational Inference (CAVI)
Assume $q(\mathbf{z})$ factorizes completely across coordinates/blocks: $q(\mathbf{z}) = \prod_{j=1}^M q_j(z_j)$.
Let's derive the **exact optimal factor $q_j^*(z_j)$** holding all other factors $q_{-j}$ fixed!
Write the ELBO $\mathcal{L}(q) = \mathbb{E}_q[\log p(\mathbf{x}, \mathbf{z})] - \mathbb{E}_q[\log q(\mathbf{z})]$ and isolate terms depending on $q_j$:
$$\begin{aligned}
\mathcal{L}(q) &= \int q_j(z_j) \Big(\mathbb{E}_{q_{-j}}[\log p(\mathbf{x}, \mathbf{z})]\Big) dz_j - \int q_j(z_j) \log q_j(z_j)\, dz_j + \text{const}(q_{-j}) \\
&= -D_{\text{KL}}\Big(q_j(z_j) \,\Big\|\, \frac{1}{Z_j}\exp\big(\mathbb{E}_{q_{-j}}[\log p(\mathbf{x}, \mathbf{z})]\big)\Big) + \text{const}
\end{aligned}$$
Maximizing the ELBO sets $D_{\text{KL}} = 0$, giving the **CAVI Update**:
$$\log q_j^*(z_j) = \mathbb{E}_{q_{-j}}\big[\log p(\mathbf{x}, \mathbf{z})\big] + \text{const} = \mathbb{E}_{q_{-j}}\big[\log p(z_j \mid \mathbf{z}_{-j}, \mathbf{x})\big] + \text{const}$$

### 2.2 Why Mean-Field VI Underestimates Posterior Variance
Suppose the true posterior $p(z_1, z_2 \mid \mathbf{x})$ is a tilted correlated 2D Gaussian $\mathcal{N}(\mathbf{0}, \Sigma)$ with precision $\Lambda = \Sigma^{-1} = \begin{bmatrix} \Lambda_{11} & \Lambda_{12} \\ \Lambda_{12} & \Lambda_{22} \end{bmatrix}$. Applying CAVI to $q(z_1)q(z_2)$ gives $q_1^*(z_1) = \mathcal{N}(0, \Lambda_{11}^{-1})$!
Since $\Sigma_{11} = (\Lambda_{11} - \Lambda_{12}^2/\Lambda_{22})^{-1} > \Lambda_{11}^{-1}$ whenever $\Lambda_{12} \neq 0$, **Mean-Field VI captures the conditional variance $\Lambda_{11}^{-1}$ rather than the larger marginal variance $\Sigma_{11}$**, systematically **underestimating uncertainty**!

### 2.3 Black-Box VI (BBVI): Score Function vs. Pathwise Gradient
When $\mathbb{E}_{q_\phi}[f(\mathbf{z})]$ has no closed form:
- **Score-Function (REINFORCE) Estimator:** $\nabla_\phi \mathbb{E}_{q_\phi}[f(\mathbf{z})] = \mathbb{E}_{q_\phi}[f(\mathbf{z}) \nabla_\phi \log q_\phi(\mathbf{z})]$. Works for discrete $\mathbf{z}$, high variance (needs control variates).
- **Pathwise (Reparameterization) Estimator:** $\mathbf{z} = g_\phi(\boldsymbol{\epsilon}), \boldsymbol{\epsilon} \sim p(\boldsymbol{\epsilon}) \implies \nabla_\phi \mathbb{E}_{q_\phi}[f(\mathbf{z})] = \mathbb{E}_{p(\boldsymbol{\epsilon})}[\nabla_{\mathbf{z}} f(\mathbf{z}) \nabla_\phi g_\phi(\boldsymbol{\epsilon})]$. Much lower variance for continuous $\mathbf{z}$.

### 2.4 Laplace Approximation
Approximate $p(\boldsymbol{\theta} \mid \mathcal{D}) \propto \exp(\log p(\mathcal{D}, \boldsymbol{\theta}))$ by a second-order Taylor expansion around the MAP mode $\hat{\boldsymbol{\theta}}_{\text{MAP}}$:
$$p(\boldsymbol{\theta} \mid \mathcal{D}) \approx \mathcal{N}\big(\hat{\boldsymbol{\theta}}_{\text{MAP}},\; H^{-1}\big), \qquad H = -\nabla_{\boldsymbol{\theta}}^2 \log p(\mathcal{D}, \boldsymbol{\theta})\big|_{\hat{\boldsymbol{\theta}}_{\text{MAP}}}$$

---

## 3. Worked Numericals

### Numerical 1: Mean-Field Variance Underestimation on a Correlated 2D Gaussian
Let $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \Sigma)$ with $\Sigma = \begin{bmatrix} 1 & 0.8 \\ 0.8 & 1 \end{bmatrix}$. Compare the true marginal variance $\Sigma_{11}$ vs. the optimal Mean-Field VI variance $\sigma_{q_1}^2$.

**Solution:**
1. Precision matrix: $\det(\Sigma) = 1 - 0.64 = 0.36$, so $\Lambda = \Sigma^{-1} = \frac{1}{0.36}\begin{bmatrix} 1 & -0.8 \\ -0.8 & 1 \end{bmatrix}$.
2. True marginal variance: $\Sigma_{11} = \mathbf{1.0}$.
3. Mean-Field VI variance: $\sigma_{q_1}^2 = \Lambda_{11}^{-1} = \mathbf{0.36}$ (underestimates true variance by $64\%$!).

---

## 4. Checklist
- [ ] Derive the CAVI update $\log q_j^*(z_j) = \mathbb{E}_{q_{-j}}[\log p(\mathbf{x}, \mathbf{z})] + c$.
- [ ] Explain why Reverse KL / Mean-Field underestimates marginal variance.
- [ ] Run [mod01_vi_pytorch.py](mod01_vi_pytorch.py) to verify CAVI on a correlated 2D Gaussian.
