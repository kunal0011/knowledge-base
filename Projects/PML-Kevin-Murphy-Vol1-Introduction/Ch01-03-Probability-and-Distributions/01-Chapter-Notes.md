# Chapters 1–3: Probability, Multivariate Distributions, and Exponential Families

> **Book:** Kevin P. Murphy, *Probabilistic Machine Learning: An Introduction* (Vol. 1), Part I (Ch. 1–3)  
> **Companion Lab:** [ch01_03_prob_pytorch.py](ch01_03_prob_pytorch.py)

---

## 1. Key Intuition & Probabilistic Worldview (Ch. 1–2)

Murphy's central thesis is that **Machine Learning is inverse probability**:
- **Forward problem:** Given hidden parameters $\boldsymbol{\theta}$ (e.g., class means, neural weights), what data $\mathcal{D}$ do we expect? $p(\mathcal{D} \mid \boldsymbol{\theta})$.
- **Inverse problem (Learning):** Given observed data $\mathcal{D}$, what are the plausible parameters $\boldsymbol{\theta}$ and future predictions $y^*$?
  $$p(\boldsymbol{\theta} \mid \mathcal{D}) = \frac{p(\mathcal{D} \mid \boldsymbol{\theta})\, p(\boldsymbol{\theta})}{p(\mathcal{D})}, \qquad p(y^* \mid \mathbf{x}^*, \mathcal{D}) = \int p(y^* \mid \mathbf{x}^*, \boldsymbol{\theta})\, p(\boldsymbol{\theta} \mid \mathcal{D})\, d\boldsymbol{\theta}$$

Two fundamental rules govern *all* probabilistic reasoning:
1. **Sum Rule (Marginalization):** $p(X) = \sum_Y p(X, Y)$ (or $\int p(X, Y)\, dY$).
2. **Product Rule (Chain Rule):** $p(X, Y) = p(X \mid Y)\, p(Y) = p(Y \mid X)\, p(X)$.

---

## 2. Rigorous Mathematical Formulations & Derivations (Ch. 2–3)

### 2.1 Change of Variables (Jacobian Determinant)
If $\mathbf{x} \sim p_X(\mathbf{x})$ in $\mathbb{R}^d$ and $\mathbf{y} = f(\mathbf{x})$ is a smooth bijection (diffeomorphism) with inverse $\mathbf{x} = f^{-1}(\mathbf{y})$:
$$p_Y(\mathbf{y}) = p_X\big(f^{-1}(\mathbf{y})\big) \left|\det J_{f^{-1}}(\mathbf{y})\right| = p_X(\mathbf{x}) \left|\det J_f(\mathbf{x})\right|^{-1}$$
**Why?** Probability mass inside an infinitesimal volume $d\mathbf{x}$ must equal the mass inside the transformed volume $d\mathbf{y} = |\det J_f(\mathbf{x})|\, d\mathbf{x}$. This single formula underpins **Normalizing Flows**, **VAE reparameterization**, and **SAC's squashed Gaussian**!

### 2.2 Multivariate Gaussian & Linear-Gaussian Systems (Ch. 3.2–3.3)
Let $\mathbf{x} \sim \mathcal{N}(\boldsymbol{\mu}_x, \Sigma_x)$ and $\mathbf{y} \mid \mathbf{x} \sim \mathcal{N}(W\mathbf{x} + \mathbf{b}, \Sigma_y)$ (a linear-Gaussian model—the building block of Kalman Filters, PPCA, and Bayesian Linear Regression!).
1. **Marginal of $\mathbf{y}$:**
   $$\mathbf{y} \sim \mathcal{N}\big(W\boldsymbol{\mu}_x + \mathbf{b},\; \Sigma_y + W \Sigma_x W^T\big)$$
2. **Exact Posterior $\mathbf{x} \mid \mathbf{y}$ (Bayes' Rule for Gaussians):**
   $$\mathbf{x} \mid \mathbf{y} \sim \mathcal{N}(\boldsymbol{\mu}_{x\mid y},\; \Sigma_{x\mid y})$$
   where the **precision** (inverse covariance) adds cleanly:
   $$\Sigma_{x\mid y}^{-1} = \Sigma_x^{-1} + W^T \Sigma_y^{-1} W$$
   $$\boldsymbol{\mu}_{x\mid y} = \Sigma_{x\mid y}\Big(W^T \Sigma_y^{-1}(\mathbf{y} - \mathbf{b}) + \Sigma_x^{-1}\boldsymbol{\mu}_x\Big)$$
   *Proof sketch:* Sum the two quadratic log-densities $-\frac{1}{2}(\mathbf{x} - \boldsymbol{\mu}_x)^T \Sigma_x^{-1}(\mathbf{x} - \boldsymbol{\mu}_x) - \frac{1}{2}(\mathbf{y} - W\mathbf{x} - \mathbf{b})^T \Sigma_y^{-1}(\mathbf{y} - W\mathbf{x} - \mathbf{b})$ and complete the square in $\mathbf{x}$!

### 2.3 Exponential Family Distributions (Ch. 3.4)
A distribution belongs to the **Exponential Family** if its density/PMF has the canonical form:
$$p(\mathbf{x} \mid \boldsymbol{\eta}) = h(\mathbf{x}) \exp\Big(\boldsymbol{\eta}^T \boldsymbol{\phi}(\mathbf{x}) - A(\boldsymbol{\eta})\Big)$$
where:
- $\boldsymbol{\eta}$: **natural (canonical) parameters**
- $\boldsymbol{\phi}(\mathbf{x})$: **sufficient statistics** (everything you need from data $\mathbf{x}$ to estimate $\boldsymbol{\eta}$!)
- $A(\boldsymbol{\eta}) = \log \int h(\mathbf{x}) \exp(\boldsymbol{\eta}^T \boldsymbol{\phi}(\mathbf{x}))\, d\mathbf{x}$: **log-partition function** (cumulant generating function)

**Magic Property of $A(\boldsymbol{\eta})$ (Deriving Moments by Differentiation):**
Differentiate $A(\boldsymbol{\eta}) = \log Z(\boldsymbol{\eta})$ w.r.t. $\boldsymbol{\eta}$:
$$\nabla_{\boldsymbol{\eta}} A(\boldsymbol{\eta}) = \frac{1}{Z(\boldsymbol{\eta})} \int h(\mathbf{x}) \boldsymbol{\phi}(\mathbf{x}) e^{\boldsymbol{\eta}^T \boldsymbol{\phi}(\mathbf{x})} d\mathbf{x} = \mathbb{E}_{p(\mathbf{x}\mid\boldsymbol{\eta})}\big[\boldsymbol{\phi}(\mathbf{x})\big]$$
Differentiate a second time:
$$\nabla_{\boldsymbol{\eta}}^2 A(\boldsymbol{\eta}) = \text{Cov}_{p(\mathbf{x}\mid\boldsymbol{\eta})}\big(\boldsymbol{\phi}(\mathbf{x})\big) \succeq 0$$
Because covariance matrices are always Positive Semidefinite ($\succeq 0$), **$A(\boldsymbol{\eta})$ is ALWAYS convex in $\boldsymbol{\eta}$**, which guarantees that **MLE for any Exponential Family is a convex optimization problem** (moment matching: $\mathbb{E}[\boldsymbol{\phi}(\mathbf{x})] = \frac{1}{N}\sum_i \boldsymbol{\phi}(\mathbf{x}_i)$)!

**Example — Bernoulli($\mu$) in Canonical Form:**
$$p(x \mid \mu) = \mu^x (1 - \mu)^{1-x} = \exp\Big(x \ln \frac{\mu}{1 - \mu} + \ln(1 - \mu)\Big)$$
Here $\eta = \ln\frac{\mu}{1 - \mu}$ (the **logit**!), $\phi(x) = x$, and $A(\eta) = -\ln(1 - \mu) = \ln(1 + e^\eta)$. Check: $A'(\eta) = \frac{e^\eta}{1 + e^\eta} = \sigma(\eta) = \mu = \mathbb{E}[x]$, and $A''(\eta) = \mu(1 - \mu) = \text{Var}(x)$!

---

## 3. Worked Numericals

### Numerical 1: 1D Linear-Gaussian Posterior (Sensor Fusion)
Suppose prior position $x \sim \mathcal{N}(\mu_0 = 0, \sigma_0^2 = 4)$ (precision $\tau_0 = 1/4 = 0.25$). A noisy sensor measures $y = x + \epsilon$ where $\epsilon \sim \mathcal{N}(0, \sigma_y^2 = 1)$ (precision $\tau_y = 1$). You observe $y = 5$. Find the posterior $x \mid y$.

**Solution:**
1. Posterior precision adds: $\tau_{\text{post}} = \tau_0 + \tau_y = 0.25 + 1.0 = 1.25 \implies \sigma_{\text{post}}^2 = \frac{1}{1.25} = 0.8$.
2. Posterior mean is the precision-weighted average:
   $$\mu_{\text{post}} = \frac{\tau_0 \mu_0 + \tau_y y}{\tau_0 + \tau_y} = \frac{0.25(0) + 1.0(5)}{1.25} = \frac{5}{1.25} = 4.0$$
Thus $x \mid (y = 5) \sim \mathcal{N}(4.0,\; 0.8)$.

### Numerical 2: Change of Variables (Log-Normal Density)
Let $X \sim \mathcal{N}(0, 1)$ and $Y = e^X$ ($y > 0$). Find $p_Y(y)$ at $y = 1$.

**Solution:**
Inverse is $x = \ln y$, with $\left|\frac{dx}{dy}\right| = \frac{1}{y}$.
$$p_Y(y) = p_X(\ln y) \cdot \frac{1}{y} = \frac{1}{y\sqrt{2\pi}} \exp\left(-\frac{(\ln y)^2}{2}\right)$$
At $y = 1$: $\ln(1) = 0 \implies p_Y(1) = \frac{1}{\sqrt{2\pi}} \approx 0.3989$.

---

## 4. Common Pitfalls & Summary Checklist

- **Pitfall 1 — Forgetting the Jacobian in Change of Variables:** $p_Y(y) \neq p_X(f^{-1}(y))$! Always multiply by $|\det J_{f^{-1}}(y)|$.
- **Pitfall 2 — Mode vs. Mean under Nonlinear Transforms:** Even though $p_X$ has mode at $0$, the mode of $Y = e^X$ is at $e^{-1} \approx 0.368$, NOT $e^0 = 1$!

**Checklist:**
- [ ] Derive $\nabla_{\boldsymbol{\eta}} A(\boldsymbol{\eta}) = \mathbb{E}[\boldsymbol{\phi}(\mathbf{x})]$ and $\nabla_{\boldsymbol{\eta}}^2 A(\boldsymbol{\eta}) = \text{Cov}(\boldsymbol{\phi}(\mathbf{x}))$.
- [ ] Compute linear-Gaussian posteriors by adding precisions.
- [ ] Run [ch01_03_prob_pytorch.py](ch01_03_prob_pytorch.py) to verify Gaussian posteriors, Jacobians, and Exponential Family moments.
