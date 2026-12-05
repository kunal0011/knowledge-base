# Chapters 19–21: Learning Theory, Probabilistic PCA, Mixture Models, and the EM Algorithm

> **Book:** Kevin P. Murphy, *Probabilistic Machine Learning: An Introduction* (Vol. 1, MIT Press, 2022), Part V (Ch. 19–21)  
> **Companion Lab:** [ch19_21_theory_pca_em_pytorch.py](ch19_21_theory_pca_em_pytorch.py)

---

## 1. Intuition & Engineering Motivation (Chapters 19–21)

Part V moves beyond supervised labels to **generalization theory** and **unsupervised / latent-variable models**:
1. **Learning Theory (Ch. 19):** When does low training error guarantee low test error? Covers **PAC Learning**, **VC Dimension**, **Rademacher Complexity**, and **Double Descent**.
2. **Dimensionality Reduction & Probabilistic PCA (Ch. 20):** Upgrades classical PCA from a linear algebra projection into a **generative latent-variable model** $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, I_K)$, $\mathbf{x} \mid \mathbf{z} \sim \mathcal{N}(W\mathbf{z} + \boldsymbol{\mu}, \sigma^2 I_D)$—allowing missing-data imputation and likelihood comparison!
3. **Mixture Models & EM (Ch. 21):** When observed data $\mathbf{x}_i$ comes from $K$ hidden clusters $z_i \in \{1, \dots, K\}$, direct MLE fails because $\log \sum_k$ couples all parameters. **Expectation-Maximization (EM)** decouples them iteratively with **guaranteed monotonic log-likelihood improvement**!

---

## 2. Learning Theory & Generalization Bounds (Chapter 19)

- **Finite Hypothesis Class $|\mathcal{H}|$ (Hoeffding + Union Bound):** With probability $\ge 1 - \delta$, every $h \in \mathcal{H}$ satisfies:

$$
R(h) \le \hat{R}_N(h) + \sqrt{\frac{\ln|\mathcal{H}| + \ln(2/\delta)}{2N}}
$$

- **Infinite Hypothesis Class (VC Dimension $d_{\text{VC}}$):** Maximum number of points $\mathcal{H}$ can shatter (assign all $2^{d_{\text{VC}}}$ binary labelings). For linear hyperplanes in $\mathbb{R}^D$, $d_{\text{VC}} = D + 1$.
- **Double Descent (Ch. 19.5):** Beyond the interpolation threshold ($P \approx N$), overparameterized models trained with SGD find smooth minimum-norm solutions whose test error drops again!

---

## 3. Probabilistic PCA & Factor Analysis (Chapter 20)

### 3.1 Generative Model & Marginal Distribution of PPCA (Tipping & Bishop, 1999)
Let latent code $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, I_K)$ ($K < D$) and $\mathbf{x} \mid \mathbf{z} \sim \mathcal{N}(W\mathbf{z} + \boldsymbol{\mu}, \sigma^2 I_D)$ with $W \in \mathbb{R}^{D \times K}$.
Using Ch. 3's Linear-Gaussian marginal formula:

$$
p(\mathbf{x}) = \mathcal{N}\big(\boldsymbol{\mu},\;\; W W^T + \sigma^2 I_D\big)
$$

And the exact latent posterior $p(\mathbf{z} \mid \mathbf{x}) = \mathcal{N}(\mathbf{m}, M^{-1}\sigma^2)$ is:

$$
M = W^T W + \sigma^2 I_K, \qquad \mathbb{E}[\mathbf{z} \mid \mathbf{x}] = M^{-1} W^T (\mathbf{x} - \boldsymbol{\mu})
$$

- **Why PPCA Beats Standard PCA:** (1) Defines a proper density $p(\mathbf{x})$ for anomaly detection & likelihood scoring; (2) uses only $O(DK)$ parameters instead of $O(D^2)$ full covariance; (3) as $\sigma^2 \to 0$, $\mathbb{E}[\mathbf{z} \mid \mathbf{x}] \to (W^T W)^{-1} W^T (\mathbf{x} - \boldsymbol{\mu})$, recovering **exact orthogonal PCA projection**!
- **Factor Analysis (FA):** Replaces isotropic noise $\sigma^2 I_D$ with diagonal $\Psi = \text{diag}(\psi_1, \dots, \psi_D)$, making FA invariant to feature scaling!

---

## 4. Mixture Models & Complete Derivation of EM (Chapter 21)

### 4.1 Why Direct MLE Fails for GMMs
For a $K$-component Gaussian Mixture Model, $p(\mathbf{x}_i \mid \theta) = \sum_{k=1}^K \pi_k \mathcal{N}(\mathbf{x}_i \mid \boldsymbol{\mu}_k, \Sigma_k)$. Taking the log produces $\sum_{i=1}^N \ln\big(\sum_{k=1}^K \pi_k \mathcal{N}(\dots)\big)$—the **sum inside the log** prevents closed-form decoupling!
*(Warning: Unregularized GMM MLE can also **collapse** a component onto a single data point $\boldsymbol{\mu}_k = \mathbf{x}_i$ with $\Sigma_k \to 0$, sending likelihood $\to +\infty$! Always add a small diagonal $\epsilon I$ or MAP Wishart prior.)*

### 4.2 Complete Proof of EM Monotonicity via the ELBO (Ch. 21.3)
For *any* variational distribution $q_i(\mathbf{z}_i)$ over latent $\mathbf{z}_i$:

$$
\log p(\mathbf{x}_i \mid \theta) = \mathbb{E}_{q_i}\left[\log \frac{p(\mathbf{x}_i, \mathbf{z}_i \mid \theta)}{q_i(\mathbf{z}_i)} \cdot \frac{q_i(\mathbf{z}_i)}{p(\mathbf{z}_i \mid \mathbf{x}_i, \theta)}\right] = \underbrace{\mathbb{E}_{q_i}\left[\log \frac{p(\mathbf{x}_i, \mathbf{z}_i \mid \theta)}{q_i(\mathbf{z}_i)}\right]}_{\mathcal{L}(q_i, \theta)\text{ (ELBO)}} + \underbrace{D_{\text{KL}}\big(q_i(\mathbf{z}_i) \,\|\, p(\mathbf{z}_i \mid \mathbf{x}_i, \theta)\big)}_{\ge 0}
$$

```mermaid
flowchart LR
    E["E-Step: Set q_i(z) = p(z | x_i, theta_t) -> KL = 0, ELBO touches log p(D | theta_t)"] --> M["M-Step: Maximize ELBO w.r.t. theta -> theta_{t+1}"]
    M -->|"log p >= ELBO >= old log p"| E
```

1. **E-step:** Fix $\theta^{(t)}$ and set $q_i^{(t)}(\mathbf{z}_i) = p(\mathbf{z}_i \mid \mathbf{x}_i, \theta^{(t)})$. Then $D_{\text{KL}} = 0$, so $\sum_i \mathcal{L}(q_i^{(t)}, \theta^{(t)}) = \log p(\mathcal{D} \mid \theta^{(t)})$.
2. **M-step:** Fix $q_i^{(t)}$ and maximize the expected complete-data log-likelihood $Q(\theta, \theta^{(t)}) = \sum_i \mathbb{E}_{q_i^{(t)}}[\log p(\mathbf{x}_i, \mathbf{z}_i \mid \theta)]$ (dropping the entropy $-\mathbb{E}_{q_i^{(t)}}[\log q_i^{(t)}]$ which is constant in $\theta$).
3. **Monotonicity:**

$$
\log p(\mathcal{D} \mid \theta^{(t+1)}) \ge \sum_{i=1}^N \mathcal{L}(q_i^{(t)}, \theta^{(t+1)}) \ge \sum_{i=1}^N \mathcal{L}(q_i^{(t)}, \theta^{(t)}) = \log p(\mathcal{D} \mid \theta^{(t)})
$$

### 4.3 Exact GMM E-Step and M-Step Equations
- **E-Step (Soft Responsibilities):**
  $$r_{ik} = p(z_i = k \mid \mathbf{x}_i, \theta^{(t)}) = \frac{\pi_k \mathcal{N}(\mathbf{x}_i \mid \boldsymbol{\mu}_k, \Sigma_k)}{\sum_{j=1}^K \pi_j \mathcal{N}(\mathbf{x}_i \mid \boldsymbol{\mu}_j, \Sigma_j)}$$
- **M-Step:** Let $N_k = \sum_{i=1}^N r_{ik}$ be the effective cluster count:
  $$\pi_k^{\text{new}} = \frac{N_k}{N}, \qquad \boldsymbol{\mu}_k^{\text{new}} = \frac{1}{N_k}\sum_{i=1}^N r_{ik} \mathbf{x}_i, \qquad \Sigma_k^{\text{new}} = \frac{1}{N_k}\sum_{i=1}^N r_{ik}(\mathbf{x}_i - \boldsymbol{\mu}_k^{\text{new}})(\mathbf{x}_i - \boldsymbol{\mu}_k^{\text{new}})^T$$

---

## 5. Worked Numericals

### Numerical 1: PPCA Covariance Matrix
In a 2D-to-1D PPCA model, $W = [2, 0]^T$ and $\sigma^2 = 1.0$. Compute the marginal covariance $\Sigma = W W^T + \sigma^2 I_2$ and its eigenvalues.

**Solution:**

$$
W W^T + \sigma^2 I_2 = \begin{bmatrix} 4 & 0 \\ 0 & 0 \end{bmatrix} + \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix} = \begin{bmatrix} 5 & 0 \\ 0 & 1 \end{bmatrix}
$$

Eigenvalues are $\lambda_1 = 5$ (signal + noise) and $\lambda_2 = 1$ (pure isotropic noise $\sigma^2$).

### Numerical 2: GMM M-Step Update
Four points $x = [1, 2, 5, 6]$ have E-step responsibilities for cluster 1 equal to $r_{:, 1} = [0.9, 0.8, 0.2, 0.1]$. Compute $\pi_1^{\text{new}}$ and $\mu_1^{\text{new}}$.

**Solution:**
- $N_1 = 0.9 + 0.8 + 0.2 + 0.1 = 2.0$.
- $\pi_1^{\text{new}} = \frac{2.0}{4} = \mathbf{0.50}$.
- $\mu_1^{\text{new}} = \frac{0.9(1) + 0.8(2) + 0.2(5) + 0.1(6)}{2.0} = \frac{0.9 + 1.6 + 1.0 + 0.6}{2.0} = \frac{4.1}{2.0} = \mathbf{2.05}$.

---

## 6. Common Pitfalls & Summary Checklist

- **Pitfall 1 — GMM Singularity Collapse:** If one Gaussian centers on a single point $\mathbf{x}_i$ and shrinks $\sigma_k \to 0$, $\mathcal{N}(\mathbf{x}_i \mid \mathbf{x}_i, \sigma_k^2) \to \infty$; always enforce `min_var` or MAP covariance priors.
- **Checklist:** [ ] Prove EM monotonic log-likelihood improvement; [ ] Derive PPCA marginal $WW^T + \sigma^2 I$; [ ] Run [ch19_21_theory_pca_em_pytorch.py](ch19_21_theory_pca_em_pytorch.py).
