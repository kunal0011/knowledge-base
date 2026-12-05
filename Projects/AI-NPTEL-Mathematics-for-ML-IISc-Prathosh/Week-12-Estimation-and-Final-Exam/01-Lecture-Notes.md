# Week 12: Parameter Estimation (MLE, MAP, Fisher Information, Cramér-Rao Bound) and Final Synthesis

> **Course:** Mathematics for Machine Learning (IISc Bengaluru — Prof. A. P. Prathosh NPTEL Style)  
> **Prerequisites:** [Week 09: Gaussians](../Week-09-Probability-and-Gaussians/01-Lecture-Notes.md), [Week 11: Information Theory](../Week-11-Information-Theory/01-Lecture-Notes.md)  
> **Companion Lab:** [week12_estimation_pytorch.py](week12_estimation_pytorch.py)

---

## 1. Intuition & Motivation (101 Story)

You flip a coin 10 times and observe 7 Heads and 3 Tails.
- **Frequentist (MLE):** *"What bias $\theta \in [0, 1]$ makes the observed data most probable?"* Maximizing $\theta^7(1-\theta)^3$ gives $\hat{\theta}_{\text{MLE}} = 0.7$.
- **Bayesian (MAP):** *"Wait—before flipping, I strongly believed most coins are nearly fair ($\theta \approx 0.5$)!"* Multiplying the likelihood by a **prior** $p(\theta)$ pulls the estimate toward $0.5$ (**regularization!**).

Now suppose you design an unbiased estimator $\hat{\theta}(X_1, \dots, X_N)$ from $N$ samples. How **accurate** (low-variance) can *any* unbiased estimator possibly be? The **Cramér-Rao Lower Bound (CRLB)** sets an absolute speed-of-light limit: no unbiased estimator can ever achieve variance smaller than $\frac{1}{\mathcal{I}_N(\theta)}$, the inverse of the **Fisher Information**!

---

## 2. Key Idea & Geometric Interpretation

### 2.1 MLE = Minimizing KL Divergence; MAP = MLE + Regularization
- **MLE as KL Minimization:** Maximizing $\frac{1}{N}\sum_{i=1}^N \log p_\theta(\mathbf{x}_i)$ as $N \to \infty$ maximizes $\mathbb{E}_{p_{\text{data}}}[\log p_\theta(\mathbf{x})] = -H(p_{\text{data}}, p_\theta) = -H(p_{\text{data}}) - D_{\text{KL}}(p_{\text{data}} \| p_\theta)$! Thus **MLE is asymptotically equivalent to minimizing Forward KL $D_{\text{KL}}(p_{\text{data}} \| p_\theta)$**!
- **MAP as Regularized MLE:**

$$
\hat{\theta}_{\text{MAP}} = \arg\max_\theta \big(\log p(\mathcal{D} \mid \theta) + \log p(\theta)\big)
$$

  - **Gaussian Prior** $\theta \sim \mathcal{N}(\mathbf{0}, \tau^2 I) \implies -\log p(\theta) = \frac{1}{2\tau^2}\|\theta\|_2^2 + \text{const}$ (**$L_2$ / Ridge Regularization**!).
  - **Laplace Prior** $p(\theta_j) \propto e^{-|\theta_j|/b} \implies -\log p(\theta) = \frac{1}{b}\|\theta\|_1 + \text{const}$ (**$L_1$ / Lasso Regularization**!).

### 2.2 Fisher Information: Curvature of Log-Likelihood
The **Score Function** is $s(\theta; X) = \nabla_\theta \log p_\theta(X)$. At the true $\theta$, $\mathbb{E}[s(\theta; X)] = 0$.
The **Fisher Information Matrix** $\mathcal{I}(\theta)$ is the covariance of the score (how sharply peaked the log-likelihood is around $\theta$):

$$
\mathcal{I}(\theta) = \mathbb{E}_{X \sim p_\theta}\Big[\nabla_\theta \log p_\theta(X) \, \nabla_\theta \log p_\theta(X)^T\Big] = -\mathbb{E}_{X \sim p_\theta}\Big[\nabla_\theta^2 \log p_\theta(X)\Big]
$$

High Fisher Information = sharp peak = tiny uncertainty about $\theta$!

---

## 3. Mathematical Formulation & Complete Derivations

### 3.1 Bias-Variance & Consistency of Gaussian MLE
For i.i.d. $X_1, \dots, X_N \sim \mathcal{N}(\mu, \sigma^2)$:

$$
\ell(\mu, \sigma^2) = -\frac{N}{2}\ln(2\pi \sigma^2) - \frac{1}{2\sigma^2}\sum_{i=1}^N (X_i - \mu)^2
$$

Setting $\frac{\partial \ell}{\partial \mu} = 0$ and $\frac{\partial \ell}{\partial (\sigma^2)} = 0$:

$$
\hat{\mu}_{\text{MLE}} = \bar{X}_N = \frac{1}{N}\sum_{i=1}^N X_i, \qquad \hat{\sigma}^2_{\text{MLE}} = \frac{1}{N}\sum_{i=1}^N (X_i - \bar{X}_N)^2
$$

Notice $\mathbb{E}[\hat{\sigma}^2_{\text{MLE}}] = \frac{N-1}{N}\sigma^2$ (**biased** by $\frac{N-1}{N}$, though consistent as $N \to \infty$!). Using $\frac{1}{N-1}$ (Bessel's correction) gives an unbiased variance estimator.

### 3.2 Proof of Fisher Information Identity & Cramér-Rao Lower Bound (CRLB)
First verify $\mathbb{E}[s(\theta; X)] = 0$ (assuming differentiation under the integral sign is valid):

$$
\mathbb{E}_\theta\left[\frac{\partial}{\partial \theta}\ln p_\theta(X)\right] = \int p_\theta(x) \frac{\partial_\theta p_\theta(x)}{p_\theta(x)} dx = \frac{\partial}{\partial \theta} \int p_\theta(x)\, dx = \frac{\partial}{\partial \theta}(1) = 0
$$

Differentiating $\int p_\theta(x) \partial_\theta \ln p_\theta(x) dx = 0$ one more time w.r.t. $\theta$ via product rule gives:

$$
\int (\partial_\theta p_\theta) (\partial_\theta \ln p_\theta) dx + \int p_\theta (\partial_\theta^2 \ln p_\theta) dx = 0 \implies \mathbb{E}\big[(\partial_\theta \ln p_\theta)^2\big] = -\mathbb{E}\big[\partial_\theta^2 \ln p_\theta\big] = \mathcal{I}(\theta)
$$

**CRLB Proof (1D Unbiased Estimator $\hat{\theta}(X)$):**
Since $\mathbb{E}_\theta[\hat{\theta}(X)] = \theta$, differentiating both sides w.r.t. $\theta$:

$$
1 = \frac{\partial}{\partial \theta} \int \hat{\theta}(x) p_\theta(x)\, dx = \int \hat{\theta}(x) p_\theta(x) s(\theta; x)\, dx = \mathbb{E}_\theta\big[\hat{\theta}(X) s(\theta; X)\big]
$$

Since $\mathbb{E}[s(\theta; X)] = 0$, we can subtract $\theta \mathbb{E}[s(\theta; X)] = 0$:

$$
1 = \mathbb{E}_\theta\big[(\hat{\theta}(X) - \theta)\, s(\theta; X)\big] = \text{Cov}\big(\hat{\theta}(X), s(\theta; X)\big)
$$

Apply the **Cauchy-Schwarz Inequality** $\big(\text{Cov}(A, B)\big)^2 \le \text{Var}(A)\text{Var}(B)$:

$$
1 \le \text{Var}_\theta(\hat{\theta}(X)) \cdot \underbrace{\text{Var}_\theta(s(\theta; X))}_{\mathcal{I}_N(\theta)} \implies \text{Var}_\theta(\hat{\theta}(X)) \ge \frac{1}{\mathcal{I}_N(\theta)} = \frac{1}{N \mathcal{I}_1(\theta)} \qquad \blacksquare
$$

*(Equality holds iff $\hat{\theta}(X) - \theta \propto s(\theta; X)$, i.e., an **efficient** estimator exists in exponential families!)*

---

## 4. Research Context & Landmark References

| Reference | Authors / Year | Relevance to ML |
| :--- | :--- | :--- |
| **Statistical Inference** | Casella & Berger (2002) | Classic treatment of MLE, MAP, sufficiency, and CRLB. |
| **Natural Gradient Works Efficiently in Learning** | Amari (1998) | Used the Fisher Information Matrix $\mathcal{I}(\theta)^{-1}$ as the Riemannian metric for optimization (precursor to TRPO). |

---

## 5. Worked Numericals

### Numerical 1: Fisher Information & CRLB for Bernoulli($\theta$)
For $X \sim \text{Bernoulli}(\theta)$, $p_\theta(x) = \theta^x (1-\theta)^{1-x}$. Compute $\mathcal{I}_1(\theta)$ and the CRLB for $N$ i.i.d. samples, and check if $\hat{\theta}_{\text{MLE}} = \bar{X}_N$ achieves it!

**Solution:**
1. $\ln p_\theta(x) = x \ln\theta + (1 - x)\ln(1 - \theta)$.
2. First derivative: $\frac{\partial \ln p}{\partial \theta} = \frac{x}{\theta} - \frac{1 - x}{1 - \theta}$.
3. Second derivative: $\frac{\partial^2 \ln p}{\partial \theta^2} = -\frac{x}{\theta^2} - \frac{1 - x}{(1 - \theta)^2}$.
4. Take $-\mathbb{E}[\cdot]$ using $\mathbb{E}[X] = \theta$:

$$
\mathcal{I}_1(\theta) = \frac{\theta}{\theta^2} + \frac{1 - \theta}{(1 - \theta)^2} = \frac{1}{\theta} + \frac{1}{1 - \theta} = \frac{1}{\theta(1 - \theta)}
$$

5. CRLB for $N$ samples: $\text{Var}(\hat{\theta}) \ge \frac{1}{N \mathcal{I}_1(\theta)} = \frac{\theta(1 - \theta)}{N}$.
6. Variance of $\bar{X}_N$: $\text{Var}(\bar{X}_N) = \frac{\text{Var}(X_1)}{N} = \frac{\theta(1 - \theta)}{N}$ — **$\hat{\theta}_{\text{MLE}}$ achieves the exact CRLB!**

### Numerical 2: Beta-Binomial MAP Estimate
We observe $k = 7$ Heads in $N = 10$ flips, with Beta prior $\text{Beta}(\alpha = 3, \beta = 3)$ ($p(\theta) \propto \theta^{\alpha - 1}(1 - \theta)^{\beta - 1}$). Compute $\hat{\theta}_{\text{MAP}}$.

**Solution:**
Posterior is $\text{Beta}(\alpha + k, \beta + N - k) = \text{Beta}(10, 6)$. Mode of $\text{Beta}(a, b)$ ($a, b > 1$) is $\frac{a - 1}{a + b - 2}$:

$$
\hat{\theta}_{\text{MAP}} = \frac{10 - 1}{10 + 6 - 2} = \frac{9}{14} \approx 0.6429 \quad (\text{shrunk from } \hat{\theta}_{\text{MLE}} = 0.7 \text{ toward } 0.5!)
$$

---

### Numerical 3: Gaussian MLE Bias (Bessel's Correction)

Given $N = 2$ samples $X = [2, 6]$ from $\mathcal{N}(\mu, \sigma^2)$, compare $\hat{\sigma}^2_{\text{MLE}}$ vs. the unbiased sample variance $s^2$.

**Solution:**
Sample mean $\bar{X} = \frac{2 + 6}{2} = 4$. Sum of squares $= (2-4)^2 + (6-4)^2 = 8$.
- $\hat{\sigma}^2_{\text{MLE}} = \frac{8}{2} = \mathbf{4.0}$ (biased downward by $\frac{N-1}{N} = 0.5$).
- Unbiased $s^2 = \frac{8}{2 - 1} = \mathbf{8.0}$.

### Numerical 4: Laplace Prior $\to L_1$ MAP Threshold

For 1D observation $x = 3.0$ with likelihood $\mathcal{N}(x; \theta, \sigma^2=1)$ and Laplace prior $p(\theta) \propto e^{-|\theta|/b}$ ($b = 0.5$, penalty $\lambda = 1/b = 2$), minimize $\frac{1}{2}(\theta - 3)^2 + 2|\theta|$.

**Solution:**
Setting derivative $(\theta - 3) + 2 = 0 \implies \hat{\theta}_{\text{MAP}} = 3 - 2 = \mathbf{1.0}$ (soft-thresholded toward $0$ by $\lambda \sigma^2 = 2$!).

---

## 6. Common Pitfalls & Summary Checklist

- **Pitfall 1 — Confusing Bias with Variance in $\hat{\sigma}^2_{\text{MLE}}$:** $\frac{1}{N}\sum (X_i - \bar{X})^2$ is the exact MLE, yet is biased by $\frac{N-1}{N}$; $\frac{1}{N-1}\sum (X_i - \bar{X})^2$ is unbiased.
- **Pitfall 2 — Course-Wide Synthesis:** Linear Algebra (Subspaces, OLS, Spectral/PCA, SVD) + Calculus & Convexity (Hessians, GD, KKT/SVMs) + Probability & Information Theory (Gaussians, Concentration, KL, Fisher/CRLB) form the complete mathematical foundation of modern Machine Learning.

**Checklist:**
- [ ] Prove that MLE minimizes Forward KL $D_{\text{KL}}(p_{\text{data}} \| p_\theta)$ and MAP adds prior regularization.
- [ ] Derive the Cramér-Rao Lower Bound via Cauchy-Schwarz on the score function.
- [ ] Run [week12_estimation_pytorch.py](week12_estimation_pytorch.py) to verify MLE, MAP, and CRLB variance numerically.
