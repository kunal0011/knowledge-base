# Chapter 11: Bayesian Inference

> **Reference:** Wasserman, *All of Statistics*, Ch. 11  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch11_bayesian.py](ch11_bayesian.py)

---

## 11.1 The Bayesian Paradigm vs. Frequentist Inference

### Beginner's Intuition: Treating $\theta$ as Random
- **Frequentist:** $\theta$ is a *fixed, unknown constant*; data $X$ is random. A $95\%$ CI means *"95% of intervals built this way will trap $\theta$."*
- **Bayesian:** Before seeing data, represent your uncertainty about $\theta$ with a **Prior** $f(\theta)$. After seeing data $X^n$, update via Bayes' Rule to get the **Posterior**:

$$
f(\theta \mid X^n) = \frac{\mathcal{L}_n(\theta) f(\theta)}{\int \mathcal{L}_n(\theta') f(\theta') \, d\theta'} \propto \mathcal{L}_n(\theta) f(\theta)
$$

- **Credible Interval:** $P(\theta \in [a, b] \mid X^n) = 0.95$ (literally a $95\%$ probability statement about $\theta$ given the data!).
- **Posterior Predictive Distribution:** $f(x_{\text{new}} \mid X^n) = \int f(x_{\text{new}} \mid \theta) f(\theta \mid X^n) \, d\theta$.

---

## 11.2 Conjugate Priors & Large-Sample Convergence

A prior is **conjugate** if the posterior belongs to the same family:
1. **Beta–Binomial:** $\theta \sim \operatorname{Beta}(\alpha, \beta)$, $X \mid \theta \sim \operatorname{Bin}(n, \theta) \implies \theta \mid X \sim \operatorname{Beta}(\alpha + X, \, \beta + n - X)$.
   - Notice the posterior mean is a **weighted average** of prior mean and MLE:

$$
\bar{\theta}_{\text{post}} = \frac{\alpha + X}{\alpha + \beta + n} = \left(\frac{\alpha+\beta}{\alpha+\beta+n}\right)\frac{\alpha}{\alpha+\beta} + \left(\frac{n}{\alpha+\beta+n}\right)\hat{p}_{\text{MLE}}
$$

2. **Normal–Normal:** $\theta \sim \mathcal{N}(\mu_0, \tau_0^2)$, $X_1, \dots, X_n \mid \theta \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(\theta, \sigma^2)$:
   Precisions ($\text{precision} = 1/\text{variance}$) **add**! $\frac{1}{\tau_n^2} = \frac{1}{\tau_0^2} + \frac{n}{\sigma^2}$, and $\mu_n = \tau_n^2 \left(\frac{\mu_0}{\tau_0^2} + \frac{n \bar{X}}{\sigma^2}\right)$.
- **Bernstein–von Mises Theorem:** As $n \to \infty$, the prior washes out and the posterior converges to $\mathcal{N}(\hat{\theta}_{\text{MLE}}, \, (n I(\hat{\theta}))^{-1})$!

---

## 11.3 Step-by-Step "Trivial" Details Explained

- **Why can we drop the denominator $f(X^n)$ and just write $f(\theta \mid X^n) \propto \mathcal{L}_n(\theta) f(\theta)$?**
  Because $f(X^n) = \int \mathcal{L}_n(\theta') f(\theta')\,d\theta'$ does **not** depend on $\theta$ — it is just a constant number that makes the posterior integrate to $1$! Once you recognize the shape in $\theta$ (e.g., $\theta^{\alpha'-1}(1-\theta)^{\beta'-1}$ is $\operatorname{Beta}(\alpha', \beta')$), the normalizing constant is uniquely fixed automatically!
- **Why do precisions ($1/\sigma^2$) add in Normal–Normal updating?**
  In the exponent of a Normal PDF, $\theta$ appears inside $-\frac{1}{2\sigma^2}(\theta - \mu)^2 = -\frac{\tau}{2}\theta^2 + \tau\mu\theta + \text{const}$ (where precision $\tau = 1/\sigma^2$). Multiplying two Normal PDFs adds their exponents, so the $\theta^2$ coefficients simply **add**: $\tau_{\text{post}} = \tau_0 + n\tau_{\text{data}}$!
