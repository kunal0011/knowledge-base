# Chapters 1–3: Foundations, Probability, Multivariate Distributions, and Exponential Families

> **Book:** Kevin P. Murphy, *Probabilistic Machine Learning: An Introduction* (Vol. 1, MIT Press, 2022), Part I (Ch. 1–3)  
> **Companion Lab:** [ch01_03_prob_pytorch.py](ch01_03_prob_pytorch.py)

---

## 1. Intuition & Probabilistic Worldview (Chapter 1)

Kevin Murphy opens *Probabilistic Machine Learning* with a unifying thesis: **Machine Learning is inverse probability**.
- **Forward Modeling:** Given a latent state of nature $\boldsymbol{\theta}$ (e.g., disease status, class prototype, or neural network weights), probability theory specifies the distribution of observables $\mathcal{D}$: $p(\mathcal{D} \mid \boldsymbol{\theta})$.
- **Inverse Modeling (Learning & Prediction):** Given observed data $\mathcal{D} = \{(\mathbf{x}_n, y_n)\}_{n=1}^N$, we invert the generative direction via **Bayes' Rule** to infer the posterior over parameters $\boldsymbol{\theta}$ and marginalize over parameter uncertainty when predicting future labels $y_*$:

$$
p(\boldsymbol{\theta} \mid \mathcal{D}) = \frac{p(\mathcal{D} \mid \boldsymbol{\theta})\, p(\boldsymbol{\theta})}{p(\mathcal{D})}, \qquad p(y_* \mid \mathbf{x}_*, \mathcal{D}) = \int p(y_* \mid \mathbf{x}_*, \boldsymbol{\theta})\, p(\boldsymbol{\theta} \mid \mathcal{D})\, d\boldsymbol{\theta}
$$

```mermaid
flowchart LR
    Prior["Prior p(theta)"] -->|"Multiply by Likelihood p(D | theta)"| Unnorm["Joint p(D, theta)"]
    Unnorm -->|"Normalize by Evidence p(D)"| Post["Posterior p(theta | D)"]
    Post -->|"Integrate over theta"| Pred["Posterior Predictive p(y* | x*, D)"]
```

### Epistemic vs. Aleatoric Uncertainty (Ch. 1.2)
- **Aleatoric Uncertainty:** Irreducible randomness inherent in the data-generating process (e.g., sensor noise $\sigma^2$ or overlapping class labels). Collecting more data does *not* eliminate it.
- **Epistemic Uncertainty:** Uncertainty about the true model parameters $\boldsymbol{\theta}$ due to finite data $N$. As $N \to \infty$, epistemic uncertainty shrinks to $0$ (captured by the posterior width $\text{Var}(\boldsymbol{\theta} \mid \mathcal{D})$).

---

## 2. Univariate Probability, Rules & Change of Variables (Chapter 2)

### 2.1 The Two Fundamental Rules of Probability
Everything in probabilistic modeling follows from just two axioms:
1. **Sum Rule (Marginalization):** $p(X) = \sum_{Y} p(X, Y)$ (or $\int p(X, Y)\, dY$).
2. **Product Rule (Chain Rule):** $p(X, Y) = p(X \mid Y)\, p(Y) = p(Y \mid X)\, p(X)$.

From these two rules, **Bayes' Rule** is an immediate one-line corollary: $p(Y \mid X) = \frac{p(X \mid Y)p(Y)}{\sum_{y'} p(X \mid Y=y')p(Y=y')}$.

### 2.2 Change of Variables Theorem (Exact Derivation)
Suppose $\mathbf{x} \sim p_X(\mathbf{x})$ in $\mathbb{R}^d$ and $\mathbf{y} = f(\mathbf{x})$ is a smooth bijection (diffeomorphism) with inverse $\mathbf{x} = f^{-1}(\mathbf{y})$.
Because probability mass inside an infinitesimal hypercube $d\mathbf{x}$ must be conserved in the mapped region $d\mathbf{y}$:

$$
p_Y(\mathbf{y})\, |d\mathbf{y}| = p_X(\mathbf{x})\, |d\mathbf{x}|
$$

Since a smooth map $f$ locally acts like its linear **Jacobian** matrix $J_f(\mathbf{x}) = \frac{\partial \mathbf{y}}{\partial \mathbf{x}}$, which scales $d$-dimensional volume by $\left|\det J_f(\mathbf{x})\right|$, we obtain:

$$
p_Y(\mathbf{y}) = p_X\big(f^{-1}(\mathbf{y})\big) \left|\det J_{f^{-1}}(\mathbf{y})\right| = p_X(\mathbf{x}) \left|\det J_f(\mathbf{x})\right|^{-1}
$$

**Why This Matters in Deep Learning & RL:**
- **Normalizing Flows (Vol. 2):** Chain invertible neural layers $f_1, \dots, f_K$ to compute exact $\log p(\mathbf{x})$.
- **Soft Actor-Critic (SAC):** Computes exact log-density of squashed Gaussian actions $a = \tanh(u)$ via $-\sum_i \log(1 - \tanh^2(u_i))$.

### 2.3 Key Univariate Distributions Covered in Ch. 2
| Distribution | Support | Mean | Variance | Use Case |
| :--- | :--- | :--- | :--- | :--- |
| **Bernoulli($\mu$)** | $\{0, 1\}$ | $\mu$ | $\mu(1-\mu)$ | Binary classification |
| **Categorical($\boldsymbol{\mu}$)** | $\{1, \dots, C\}$ | $\boldsymbol{\mu}$ | $\text{diag}(\boldsymbol{\mu}) - \boldsymbol{\mu}\boldsymbol{\mu}^T$ | Multi-class Softmax |
| **Poisson($\lambda$)** | $\{0, 1, 2, \dots\}$ | $\lambda$ | $\lambda$ | Count data / event arrivals |
| **Gaussian $\mathcal{N}(\mu, \sigma^2)$** | $\mathbb{R}$ | $\mu$ | $\sigma^2$ | Regression, max-entropy for fixed $(\mu, \sigma^2)$ |
| **Student-$t$($\nu, \mu, \sigma^2$)** | $\mathbb{R}$ | $\mu$ ($\nu>1$) | $\frac{\nu}{\nu-2}\sigma^2$ ($\nu>2$) | Heavy-tailed robust regression |
| **Beta($\alpha, \beta$)** | $[0, 1]$ | $\frac{\alpha}{\alpha+\beta}$ | $\frac{\alpha\beta}{(\alpha+\beta)^2(\alpha+\beta+1)}$ | Prior for Bernoulli probability |
| **Gamma($a, b$)** | $(0, \infty)$ | $a/b$ | $a/b^2$ | Prior for precision $\tau = 1/\sigma^2$ |

---

## 3. Multivariate Gaussians, Linear-Gaussian Systems & Exponential Families (Chapter 3)

### 3.1 Multivariate Gaussian (MVN) & Precision Matrix Interpretation
The density of $\mathbf{x} \sim \mathcal{N}(\boldsymbol{\mu}, \Sigma)$ ($\Sigma \succ 0$ in $\mathbb{R}^D$) is:

$$
p(\mathbf{x} \mid \boldsymbol{\mu}, \Sigma) = \frac{1}{(2\pi)^{D/2} |\Sigma|^{1/2}} \exp\left(-\frac{1}{2}(\mathbf{x} - \boldsymbol{\mu})^T \Sigma^{-1} (\mathbf{x} - \boldsymbol{\mu})\right)
$$

- **Marginal vs. Conditional Independence:** $\Sigma_{ij} = 0$ means $X_i$ and $X_j$ are *marginally* independent. By contrast, $(\Sigma^{-1})_{ij} = 0$ in the **precision matrix** $\Lambda = \Sigma^{-1}$ means $X_i \perp X_j \mid \mathbf{x}_{-\{i,j\}}$ (**conditionally independent**, forming the edges of a Gaussian Graphical Model!).

### 3.2 Complete Derivation of Linear-Gaussian Posterior (Ch. 3.3)
Consider the canonical Linear-Gaussian model:

$$
\mathbf{x} \sim \mathcal{N}(\boldsymbol{\mu}_x, \Sigma_x), \qquad \mathbf{y} \mid \mathbf{x} \sim \mathcal{N}(W\mathbf{x} + \mathbf{b}, \Sigma_y)
$$

We want the exact posterior $p(\mathbf{x} \mid \mathbf{y}) = \mathcal{N}(\boldsymbol{\mu}_{x\mid y}, \Sigma_{x\mid y})$.
**Step 1:** Write the log-joint density (dropping terms independent of $\mathbf{x}$):

$$
\log p(\mathbf{x}, \mathbf{y}) = -\frac{1}{2}(\mathbf{x} - \boldsymbol{\mu}_x)^T \Sigma_x^{-1}(\mathbf{x} - \boldsymbol{\mu}_x) - \frac{1}{2}(\mathbf{y} - W\mathbf{x} - \mathbf{b})^T \Sigma_y^{-1}(\mathbf{y} - W\mathbf{x} - \mathbf{b}) + \text{const}
$$

**Step 2:** Collect the quadratic term in $\mathbf{x}$ ($\mathbf{x}^T (\dots) \mathbf{x}$):

$$
-\frac{1}{2}\mathbf{x}^T \big(\Sigma_x^{-1} + W^T \Sigma_y^{-1} W\big)\mathbf{x}
$$

Comparing with $-\frac{1}{2}\mathbf{x}^T \Sigma_{x\mid y}^{-1} \mathbf{x}$ gives the **posterior precision**:

$$
\Sigma_{x\mid y}^{-1} = \Sigma_x^{-1} + W^T \Sigma_y^{-1} W
$$

**Step 3:** Collect the linear term in $\mathbf{x}$ ($\mathbf{x}^T (\dots)$):

$$
\mathbf{x}^T \Big(\Sigma_x^{-1}\boldsymbol{\mu}_x + W^T \Sigma_y^{-1}(\mathbf{y} - \mathbf{b})\Big)
$$

Comparing with $\mathbf{x}^T \Sigma_{x\mid y}^{-1} \boldsymbol{\mu}_{x\mid y}$ gives the **posterior mean**:

$$
\boldsymbol{\mu}_{x\mid y} = \Sigma_{x\mid y}\Big(W^T \Sigma_y^{-1}(\mathbf{y} - \mathbf{b}) + \Sigma_x^{-1}\boldsymbol{\mu}_x\Big)
$$

And the marginal of $\mathbf{y}$ is $\mathbf{y} \sim \mathcal{N}\big(W\boldsymbol{\mu}_x + \mathbf{b},\; \Sigma_y + W \Sigma_x W^T\big)$.
This single theorem yields **Bayesian Linear Regression**, **Kalman Filtering**, and **Gaussian Process conditioning** as special cases!

### 3.3 Exponential Families & Cumulant Generating Property (Ch. 3.4)
A distribution belongs to the **Exponential Family** if it can be written as:

$$
p(\mathbf{x} \mid \boldsymbol{\eta}) = h(\mathbf{x}) \exp\Big(\boldsymbol{\eta}^T \boldsymbol{\phi}(\mathbf{x}) - A(\boldsymbol{\eta})\Big)
$$

where $\boldsymbol{\eta}$ are the **natural parameters**, $\boldsymbol{\phi}(\mathbf{x})$ is the **sufficient statistic** vector, and $A(\boldsymbol{\eta}) = \log \int h(\mathbf{x})\exp(\boldsymbol{\eta}^T\boldsymbol{\phi}(\mathbf{x}))\, d\mathbf{x}$ is the **log-partition function**.

**Exact Derivation of Moments from $A(\boldsymbol{\eta})$:**
Differentiating $A(\boldsymbol{\eta})$ with respect to $\boldsymbol{\eta}$:

$$
\nabla_{\boldsymbol{\eta}} A(\boldsymbol{\eta}) = \frac{\int h(\mathbf{x})\boldsymbol{\phi}(\mathbf{x}) e^{\boldsymbol{\eta}^T\boldsymbol{\phi}(\mathbf{x})} d\mathbf{x}}{\int h(\mathbf{x}) e^{\boldsymbol{\eta}^T\boldsymbol{\phi}(\mathbf{x})} d\mathbf{x}} = \int \boldsymbol{\phi}(\mathbf{x})\, p(\mathbf{x}\mid\boldsymbol{\eta})\, d\mathbf{x} = \mathbb{E}\big[\boldsymbol{\phi}(\mathbf{x})\big]
$$

Differentiating a second time:

$$
\nabla_{\boldsymbol{\eta}}^2 A(\boldsymbol{\eta}) = \mathbb{E}\big[\boldsymbol{\phi}(\mathbf{x})\boldsymbol{\phi}(\mathbf{x})^T\big] - \mathbb{E}[\boldsymbol{\phi}(\mathbf{x})]\mathbb{E}[\boldsymbol{\phi}(\mathbf{x})]^T = \text{Cov}\big(\boldsymbol{\phi}(\mathbf{x})\big) \succeq 0
$$

Because every covariance matrix is Positive Semidefinite ($\succeq 0$), **$A(\boldsymbol{\eta})$ is ALWAYS convex in $\boldsymbol{\eta}$**, guaranteeing that MLE for *every* Exponential Family (Gaussian, Bernoulli, Categorical, Poisson, Exponential, Dirichlet) is a **globally convex** problem solved by **moment matching**: $\mathbb{E}_{p(\cdot\mid\hat{\boldsymbol{\eta}})}[\boldsymbol{\phi}(\mathbf{x})] = \frac{1}{N}\sum_{i=1}^N \boldsymbol{\phi}(\mathbf{x}_i)$!

---

## 4. Worked Numericals

### Numerical 1: 1D Linear-Gaussian Sensor Fusion
Suppose prior state $x \sim \mathcal{N}(\mu_0 = 2, \sigma_0^2 = 4)$ (precision $\tau_0 = 0.25$). Two independent sensors observe $y_1 = 6$ (noise variance $\sigma_1^2 = 1, \tau_1 = 1$) and $y_2 = 8$ (noise variance $\sigma_2^2 = 2, \tau_2 = 0.5$). Find $p(x \mid y_1, y_2)$.

**Solution:**
1. Posterior precision adds all precisions:
   $$\tau_{\text{post}} = \tau_0 + \tau_1 + \tau_2 = 0.25 + 1.0 + 0.5 = 1.75 = \frac{7}{4} \implies \sigma_{\text{post}}^2 = \frac{4}{7} \approx 0.5714$$
2. Posterior mean is the precision-weighted sum:
   $$\mu_{\text{post}} = \frac{0.25(2) + 1.0(6) + 0.5(8)}{1.75} = \frac{0.5 + 6.0 + 4.0}{1.75} = \frac{10.5}{1.75} = \mathbf{6.0}$$
Thus $x \mid (y_1, y_2) \sim \mathcal{N}(6.0,\; 4/7)$.

### Numerical 2: Change of Variables (Log-Normal Density)
Let $X \sim \mathcal{N}(0, 1)$ and $Y = e^X$ ($y > 0$). Find $p_Y(y)$ at $y = 1$ and $y = e$.

**Solution:**
$x = \ln y$ with $\left|\frac{dx}{dy}\right| = \frac{1}{y}$, so $p_Y(y) = \frac{1}{y\sqrt{2\pi}} \exp\big(-\frac{(\ln y)^2}{2}\big)$.
- At $y = 1$: $p_Y(1) = \frac{1}{\sqrt{2\pi}} \approx \mathbf{0.3989}$.
- At $y = e$: $p_Y(e) = \frac{1}{e\sqrt{2\pi}} e^{-1/2} = \frac{1}{e^{1.5}\sqrt{2\pi}} \approx \mathbf{0.0890}$.

---

## 5. Common Pitfalls & Summary Checklist

- **Pitfall 1 — Forgetting the Jacobian in Change of Variables:** Nonlinear transforms warp volume! Always multiply by $|\det J_{f^{-1}}(\mathbf{y})|$.
- **Pitfall 2 — Mode Is Not Transform-Invariant:** The mode of $Y = e^X$ ($X \sim \mathcal{N}(0, 1)$) is $e^{-1} \approx 0.368$, NOT $e^0 = 1$.

**Checklist:**
- [ ] Derive Linear-Gaussian posterior precision and mean by completing the square.
- [ ] Prove $\nabla_{\boldsymbol{\eta}} A(\boldsymbol{\eta}) = \mathbb{E}[\boldsymbol{\phi}(\mathbf{x})]$ and $\nabla_{\boldsymbol{\eta}}^2 A(\boldsymbol{\eta}) = \text{Cov}(\boldsymbol{\phi}(\mathbf{x}))$.
- [ ] Run [ch01_03_prob_pytorch.py](ch01_03_prob_pytorch.py) to verify every identity numerically.
