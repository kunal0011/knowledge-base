# Chapters 1–3: Foundations, Probability, Multivariate Distributions, and Exponential Families

| Field | Details |
| :--- | :--- |
| **Module** | [README](../README.md) |
| **Book Chapters** | Kevin P. Murphy, *Probabilistic Machine Learning: An Introduction* (Vol. 1, MIT Press, 2022), Part I (Ch. 1–3) |
| **Prerequisites** | [AI-Probability-Blitzstein-Hwang-Stat110](../../AI-Probability-Blitzstein-Hwang-Stat110/README.md), [AI-Linear-Algebra-Gilbert-Strang](../../AI-Linear-Algebra-Gilbert-Strang/README.md) |
| **Companion Lab** | [ch01_03_prob_pytorch.py](ch01_03_prob_pytorch.py) |
| **Quiz & Solutions** | [02-Quiz-and-Solutions.md](02-Quiz-and-Solutions.md) |
| **Key Concepts** | Bayes' Rule, Epistemic vs. Aleatoric Uncertainty, Change of Variables, Precision Matrix, Linear-Gaussian Posterior, Exponential Families |

---

## 1. Chapter Overview & Visual Architecture

Part I establishes the mathematical language of probabilistic machine learning: **machine learning is inverse probability**. Rather than treating predictions as isolated point guesses, we model the joint distribution of parameters and data, invert it via Bayes' rule, and marginalize over uncertainty. Everything from Bayesian linear regression and Kalman filtering to normalizing flows and generalized linear models rests on the three pillars of this module: the sum/product rules, the Linear-Gaussian conditioning theorem, and Exponential Families.

```mermaid
flowchart LR
    Prior["Prior p(theta)"] -->|"Multiply by Likelihood p(D given theta)"| Unnorm["Joint p(D, theta)"]
    Unnorm -->|"Normalize by Evidence p(D)"| Post["Posterior p(theta given D)"]
    Post -->|"Integrate over theta"| Pred["Posterior Predictive p(y* given x*, D)"]
    LG["Linear-Gaussian Theorem (Ch. 3)"] -.->|"Closed-Form Conditioning"| Post
    EF["Exponential Families (Ch. 3)"] -.->|"Convex Log-Partition A(eta)"| MLE["Global MLE via Moment Matching"]
```

---

## 2. Beginner Intuition ("Why This Exists")

If you train a standard classifier or regressor to output a single number, it cannot tell you *why* it might be wrong:

- **Aleatoric Uncertainty:** Irreducible randomness inherent in the data-generating process (e.g., sensor noise $\sigma^2$ or overlapping class labels). Collecting more data does *not* eliminate it.
- **Epistemic Uncertainty:** Uncertainty about the true model parameters $\mathbf{\theta}$ due to finite data $N$. As $N \to \infty$, epistemic uncertainty shrinks to $0$ (captured by the posterior width $\text{Var}(\mathbf{\theta} \mid \mathcal{D})$).

Probabilistic modeling separates these two uncertainties cleanly:
- **Forward Modeling:** Given a latent state of nature $\mathbf{\theta} \in \mathbb{R}^P$, probability theory specifies the distribution of observables $\mathcal{D}$: $p(\mathcal{D} \mid \mathbf{\theta})$.
- **Inverse Modeling (Learning & Prediction):** Given observed data $\mathcal{D} = \{(\mathbf{x}_n, y_n)\}_{n=1}^N$ with $\mathbf{x}_n \in \mathbb{R}^D$, we invert the generative direction via **Bayes' Rule** to infer the posterior over parameters $\mathbf{\theta}$ and marginalize over parameter uncertainty when predicting future labels $y_*$:

$$
p(\mathbf{\theta} \mid \mathcal{D}) = \frac{p(\mathcal{D} \mid \mathbf{\theta})\, p(\mathbf{\theta})}{p(\mathcal{D})}, \qquad p(y_* \mid \mathbf{x}_*, \mathcal{D}) = \int p(y_* \mid \mathbf{x}_*, \mathbf{\theta})\, p(\mathbf{\theta} \mid \mathcal{D})\, d\mathbf{\theta}
$$

---

## 3. Core Mathematics & Derivations

### 3.1 The Two Fundamental Rules of Probability (Ch. 2.1)

Everything in probabilistic modeling follows from just two axioms:
1. **Sum Rule (Marginalization):** $p(X) = \sum_{Y} p(X, Y)$ (or $\int p(X, Y)\, dY$).
2. **Product Rule (Chain Rule):** $p(X, Y) = p(X \mid Y)\, p(Y) = p(Y \mid X)\, p(X)$.

From these two rules, **Bayes' Rule** is an immediate one-line corollary:

$$
p(Y \mid X) = \frac{p(X \mid Y)p(Y)}{\sum_{y'} p(X \mid Y=y')p(Y=y')}
$$

### 3.2 Change of Variables Theorem (Ch. 2.2)

Suppose $\mathbf{x} \sim p_X(\mathbf{x})$ in $\mathbb{R}^D$ and $\mathbf{y} = f(\mathbf{x}) \in \mathbb{R}^D$ is a smooth bijection (diffeomorphism) with inverse $\mathbf{x} = f^{-1}(\mathbf{y})$.
Because probability mass inside an infinitesimal hypercube $d\mathbf{x}$ must be conserved in the mapped region $d\mathbf{y}$:

$$
p_Y(\mathbf{y})\, |d\mathbf{y}| = p_X(\mathbf{x})\, |d\mathbf{x}|
$$

Since a smooth map $f$ locally acts like its linear **Jacobian** matrix $J_f(\mathbf{x}) = \frac{\partial \mathbf{y}}{\partial \mathbf{x}} \in \mathbb{R}^{D \times D}$, which scales $D$-dimensional volume by $\left|\det J_f(\mathbf{x})\right|$, we obtain:

$$
p_Y(\mathbf{y}) = p_X\big(f^{-1}(\mathbf{y})\big) \left|\det J_{f^{-1}}(\mathbf{y})\right| = p_X(\mathbf{x}) \left|\det J_f(\mathbf{x})\right|^{-1}
$$

**Why This Matters in Deep Learning & RL:**
- **Normalizing Flows (Vol. 2):** Chain invertible neural layers $f_1, \dots, f_K$ to compute exact $\log p(\mathbf{x})$.
- **Soft Actor-Critic (SAC):** Computes exact log-density of squashed Gaussian actions $a = \tanh(u)$ via $-\sum_i \log(1 - \tanh^2(u_i))$.

### 3.3 Key Univariate Distributions Covered in Ch. 2

| Distribution | Support | Mean | Variance | Use Case |
| :--- | :--- | :--- | :--- | :--- |
| **Bernoulli($\mu$)** | $\{0, 1\}$ | $\mu$ | $\mu(1-\mu)$ | Binary classification |
| **Categorical($\mathbf{\mu}$)** | $\{1, \dots, C\}$ | $\mathbf{\mu}$ | $\text{diag}(\mathbf{\mu}) - \mathbf{\mu}\mathbf{\mu}^T$ | Multi-class Softmax |
| **Poisson($\lambda$)** | $\{0, 1, 2, \dots\}$ | $\lambda$ | $\lambda$ | Count data / event arrivals |
| **Gaussian $\mathcal{N}(\mu, \sigma^2)$** | $\mathbb{R}$ | $\mu$ | $\sigma^2$ | Regression, max-entropy for fixed $(\mu, \sigma^2)$ |
| **Student-$t$($\nu, \mu, \sigma^2$)** | $\mathbb{R}$ | $\mu$ ($\nu>1$) | $\frac{\nu}{\nu-2}\sigma^2$ ($\nu>2$) | Heavy-tailed robust regression |
| **Beta($\alpha, \beta$)** | $[0, 1]$ | $\frac{\alpha}{\alpha+\beta}$ | $\frac{\alpha\beta}{(\alpha+\beta)^2(\alpha+\beta+1)}$ | Prior for Bernoulli probability |
| **Gamma($a, b$)** | $(0, \infty)$ | $a/b$ | $a/b^2$ | Prior for precision $\tau = 1/\sigma^2$ |

### 3.4 Multivariate Gaussian (MVN) & Precision Matrix Interpretation (Ch. 3.1)

The density of $\mathbf{x} \sim \mathcal{N}(\mathbf{\mu}, \Sigma)$ with mean $\mathbf{\mu} \in \mathbb{R}^D$ and covariance $\Sigma \in \mathbb{R}^{D \times D}$ ($\Sigma \succ 0$) is:

$$
p(\mathbf{x} \mid \mathbf{\mu}, \Sigma) = \frac{1}{(2\pi)^{D/2} |\Sigma|^{1/2}} \exp\left(-\frac{1}{2}(\mathbf{x} - \mathbf{\mu})^T \Sigma^{-1} (\mathbf{x} - \mathbf{\mu})\right)
$$

- **Marginal vs. Conditional Independence:** $\Sigma_{ij} = 0$ means $X_i$ and $X_j$ are *marginally* independent. By contrast, $(\Sigma^{-1})_{ij} = 0$ in the **precision matrix** $\Lambda = \Sigma^{-1} \in \mathbb{R}^{D \times D}$ means $X_i \perp X_j \mid \mathbf{x}_{-\{i,j\}}$ (**conditionally independent**, forming the edges of a Gaussian Graphical Model).

### 3.5 Complete Derivation of Linear-Gaussian Posterior (Ch. 3.3)

Consider the canonical Linear-Gaussian model with latent $\mathbf{x} \in \mathbb{R}^{D_x}$, observation $\mathbf{y} \in \mathbb{R}^{D_y}$, projection $W \in \mathbb{R}^{D_y \times D_x}$, and bias $\mathbf{b} \in \mathbb{R}^{D_y}$:

$$
\mathbf{x} \sim \mathcal{N}(\mathbf{\mu}_x, \Sigma_x), \qquad \mathbf{y} \mid \mathbf{x} \sim \mathcal{N}(W\mathbf{x} + \mathbf{b}, \Sigma_y)
$$

We want the exact posterior $p(\mathbf{x} \mid \mathbf{y}) = \mathcal{N}(\mathbf{\mu}_{x\mid y}, \Sigma_{x\mid y})$.

**Step 1:** Write the log-joint density (dropping terms independent of $\mathbf{x}$):

$$
\log p(\mathbf{x}, \mathbf{y}) = -\frac{1}{2}(\mathbf{x} - \mathbf{\mu}_x)^T \Sigma_x^{-1}(\mathbf{x} - \mathbf{\mu}_x) - \frac{1}{2}(\mathbf{y} - W\mathbf{x} - \mathbf{b})^T \Sigma_y^{-1}(\mathbf{y} - W\mathbf{x} - \mathbf{b}) + \text{const}
$$

**Step 2:** Collect the quadratic term in $\mathbf{x}$ ($\mathbf{x}^T (\dots) \mathbf{x}$):

$$
-\frac{1}{2}\mathbf{x}^T \big(\Sigma_x^{-1} + W^T \Sigma_y^{-1} W\big)\mathbf{x}
$$

Comparing with $-\frac{1}{2}\mathbf{x}^T \Sigma_{x\mid y}^{-1} \mathbf{x}$ gives the **posterior precision** ($\Sigma_{x\mid y}^{-1} \in \mathbb{R}^{D_x \times D_x}$):

$$
\Sigma_{x\mid y}^{-1} = \Sigma_x^{-1} + W^T \Sigma_y^{-1} W
$$

**Step 3:** Collect the linear term in $\mathbf{x}$ ($\mathbf{x}^T (\dots)$):

$$
\mathbf{x}^T \Big(\Sigma_x^{-1}\mathbf{\mu}_x + W^T \Sigma_y^{-1}(\mathbf{y} - \mathbf{b})\Big)
$$

Comparing with $\mathbf{x}^T \Sigma_{x\mid y}^{-1} \mathbf{\mu}_{x\mid y}$ gives the **posterior mean** ($\mathbf{\mu}_{x\mid y} \in \mathbb{R}^{D_x}$):

$$
\mathbf{\mu}_{x\mid y} = \Sigma_{x\mid y}\Big(W^T \Sigma_y^{-1}(\mathbf{y} - \mathbf{b}) + \Sigma_x^{-1}\mathbf{\mu}_x\Big)
$$

And the marginal of $\mathbf{y}$ is:

$$
\mathbf{y} \sim \mathcal{N}\big(W\mathbf{\mu}_x + \mathbf{b},\; \Sigma_y + W \Sigma_x W^T\big)
$$

This single theorem yields **Bayesian Linear Regression**, **Kalman Filtering**, and **Gaussian Process conditioning** as special cases.

### 3.6 Exponential Families & Cumulant Generating Property (Ch. 3.4)

A distribution belongs to the **Exponential Family** if it can be written as:

$$
p(\mathbf{x} \mid \mathbf{\eta}) = h(\mathbf{x}) \exp\Big(\mathbf{\eta}^T \mathbf{\phi}(\mathbf{x}) - A(\mathbf{\eta})\Big)
$$

where $\mathbf{\eta} \in \mathbb{R}^M$ are the **natural parameters**, $\mathbf{\phi}(\mathbf{x}) \in \mathbb{R}^M$ is the **sufficient statistic** vector, and $A(\mathbf{\eta}) = \log \int h(\mathbf{x})\exp(\mathbf{\eta}^T\mathbf{\phi}(\mathbf{x}))\, d\mathbf{x}$ is the **log-partition function**.

**Exact Derivation of Moments from $A(\mathbf{\eta})$:**
Differentiating $A(\mathbf{\eta})$ with respect to $\mathbf{\eta}$:

$$
\nabla_{\mathbf{\eta}} A(\mathbf{\eta}) = \frac{\int h(\mathbf{x})\mathbf{\phi}(\mathbf{x}) e^{\mathbf{\eta}^T\mathbf{\phi}(\mathbf{x})} d\mathbf{x}}{\int h(\mathbf{x}) e^{\mathbf{\eta}^T\mathbf{\phi}(\mathbf{x})} d\mathbf{x}} = \int \mathbf{\phi}(\mathbf{x})\, p(\mathbf{x}\mid\mathbf{\eta})\, d\mathbf{x} = \mathbb{E}\big[\mathbf{\phi}(\mathbf{x})\big]
$$

Differentiating a second time:

$$
\nabla_{\mathbf{\eta}}^2 A(\mathbf{\eta}) = \mathbb{E}\big[\mathbf{\phi}(\mathbf{x})\mathbf{\phi}(\mathbf{x})^T\big] - \mathbb{E}[\mathbf{\phi}(\mathbf{x})]\mathbb{E}[\mathbf{\phi}(\mathbf{x})]^T = \text{Cov}\big(\mathbf{\phi}(\mathbf{x})\big) \succeq 0
$$

Because every covariance matrix is Positive Semidefinite ($\succeq 0$), **$A(\mathbf{\eta})$ is ALWAYS convex in $\mathbf{\eta}$**, guaranteeing that MLE for *every* Exponential Family (Gaussian, Bernoulli, Categorical, Poisson, Exponential, Dirichlet) is a **globally convex** problem solved by **moment matching**:

$$
\mathbb{E}_{p(\cdot\mid\hat{\mathbf{\eta}})}[\mathbf{\phi}(\mathbf{x})] = \frac{1}{N}\sum_{i=1}^N \mathbf{\phi}(\mathbf{x}_i)
$$

### 3.7 Worked Numericals

#### Numerical 1: 1D Linear-Gaussian Sensor Fusion
Suppose prior state $x \sim \mathcal{N}(\mu_0 = 2, \sigma_0^2 = 4)$ (precision $\tau_0 = 0.25$). Two independent sensors observe $y_1 = 6$ (noise variance $\sigma_1^2 = 1, \tau_1 = 1$) and $y_2 = 8$ (noise variance $\sigma_2^2 = 2, \tau_2 = 0.5$). Find $p(x \mid y_1, y_2)$.

**Solution:**
1. Posterior precision adds all precisions:

$$
\tau_{\text{post}} = \tau_0 + \tau_1 + \tau_2 = 0.25 + 1.0 + 0.5 = 1.75 = \frac{7}{4} \implies \sigma_{\text{post}}^2 = \frac{4}{7} \approx 0.5714
$$

2. Posterior mean is the precision-weighted sum:

$$
\mu_{\text{post}} = \frac{0.25(2) + 1.0(6) + 0.5(8)}{1.75} = \frac{0.5 + 6.0 + 4.0}{1.75} = \frac{10.5}{1.75} = \mathbf{6.0}
$$

Thus $x \mid (y_1, y_2) \sim \mathcal{N}(6.0,\; 4/7)$.

#### Numerical 2: Change of Variables (Log-Normal Density)
Let $X \sim \mathcal{N}(0, 1)$ and $Y = e^X$ ($y > 0$). Find $p_Y(y)$ at $y = 1$ and $y = e$.

**Solution:**
$x = \ln y$ with $\left|\frac{dx}{dy}\right| = \frac{1}{y}$, so $p_Y(y) = \frac{1}{y\sqrt{2\pi}} \exp\big(-\frac{(\ln y)^2}{2}\big)$.
- At $y = 1$: $p_Y(1) = \frac{1}{\sqrt{2\pi}} \approx \mathbf{0.3989}$.
- At $y = e$: $p_Y(e) = \frac{1}{e\sqrt{2\pi}} e^{-1/2} = \frac{1}{e^{1.5}\sqrt{2\pi}} \approx \mathbf{0.0890}$.

---

## 4. Algorithms, Failure Modes & Edge Cases

### 4.1 Log-Sum-Exp & Cholesky Numerical Stability

- **Log-Domain Computation:** Multiplying many probabilities $\prod_{i=1}^N p(x_i)$ underflows float32/float64 immediately for $N > 100$. Always compute in log-space and normalize via the **log-sum-exp** trick:

$$
\log \sum_{k=1}^K e^{a_k} = m + \log \sum_{k=1}^K e^{a_k - m}, \qquad m = \max_k a_k
$$

- **Never Invert $\Sigma$ Directly:** Computing $\Sigma^{-1}$ via `inv(Sigma)` is numerically unstable and $2\text{--}3\times$ slower than Cholesky factorization $\Sigma = L L^T$ (`torch.linalg.cholesky`), which also gives $\log |\Sigma| = 2 \sum_i \log L_{ii}$ for free.

### 4.2 Common Pitfalls & Edge Cases

- **Pitfall 1 — Forgetting the Jacobian in Change of Variables:** Nonlinear transforms warp volume. Always multiply by $|\det J_{f^{-1}}(\mathbf{y})|$.
- **Pitfall 2 — Mode Is Not Transform-Invariant:** The mode of $Y = e^X$ ($X \sim \mathcal{N}(0, 1)$) is $e^{-1} \approx 0.368$, *not* $e^0 = 1$.
- **Pitfall 3 — Singular or Nearly Singular Covariance:** When $D > N$, sample covariance $\hat{\Sigma}$ is rank-deficient ($\det \hat{\Sigma} = 0$). Add diagonal jitter $\epsilon I_D$ or use a conjugate prior / Ledoit-Wolf shrinkage.

---

## 5. Lab & Companion Walkthrough

- **PyTorch Verification Lab ([ch01_03_prob_pytorch.py](ch01_03_prob_pytorch.py)):** Verifies the Change of Variables formula numerically, tests the Linear-Gaussian posterior precision and mean identities against exact sampling/matrix algebra, and checks Exponential Family moment matching ($\nabla A(\mathbf{\eta}) = \mathbb{E}[\mathbf{\phi}(\mathbf{x})]$).
- **Quiz & Solutions ([02-Quiz-and-Solutions.md](02-Quiz-and-Solutions.md)):** Practice problems covering Bayes' rule, Jacobian volume scaling, precision matrix conditional independence, and exponential family canonical forms.

---

## 6. Summary, Key Takeaways & Navigation

- **Inverse Probability:** Learning is computing $p(\mathbf{\theta} \mid \mathcal{D})$ via Bayes' rule; prediction integrates out $\mathbf{\theta}$ to combine aleatoric and epistemic uncertainty.
- **Linear-Gaussian Closure:** Conditioning and marginalizing jointly Gaussian variables stays Gaussian and yields exact closed-form precision/mean updates.
- **Exponential Family Convexity:** The log-partition function $A(\mathbf{\eta})$ is always convex ($\nabla^2 A = \text{Cov}(\mathbf{\phi}) \succeq 0$), making Exponential Family MLE globally convex.

**Checklist:**
- [ ] Derive Linear-Gaussian posterior precision and mean by completing the square.
- [ ] Prove $\nabla_{\mathbf{\eta}} A(\mathbf{\eta}) = \mathbb{E}[\mathbf{\phi}(\mathbf{x})]$ and $\nabla_{\mathbf{\eta}}^2 A(\mathbf{\eta}) = \text{Cov}(\mathbf{\phi}(\mathbf{x}))$.
- [ ] Run [ch01_03_prob_pytorch.py](ch01_03_prob_pytorch.py) to verify every identity numerically.

---

[Module Index](../README.md) | [Next: Ch 4–6 Statistics, Decision & Info Theory](../Ch04-06-Statistics-Decision-InfoTheory/01-Chapter-Notes.md) →
