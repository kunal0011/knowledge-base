# Chapter 9: Solved Numericals

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch09_mle_fisher.py](ch09_mle_fisher.py)

---

### Type 1: MLE, Fisher Information & 95% CI for Bernoulli($p$)
**Problem:** Given $n = 100$ Bernoulli trials with $X = \sum X_i = 60$ successes, find $\hat{p}_{\text{MLE}}$, Fisher info $I(p)$, $\operatorname{se}(\hat{p})$, and the $95\%$ asymptotic CI.

**Solution:**
- Log-likelihood: $\ell_n(p) = X \ln p + (n - X) \ln(1 - p)$.
- Score: $\ell_n'(p) = \frac{X}{p} - \frac{n - X}{1 - p} = 0 \implies \hat{p}_{\text{MLE}} = \frac{X}{n} = 0.60$.
- Fisher info for 1 obs: $-\mathbb{E}\left[-\frac{X_1}{p^2} - \frac{1 - X_1}{(1-p)^2}\right] = \frac{1}{p} + \frac{1}{1-p} = \frac{1}{p(1-p)}$.
- Asymptotic SE: $\widehat{\operatorname{se}} = \frac{1}{\sqrt{n I(\hat{p})}} = \sqrt{\frac{\hat{p}(1-\hat{p})}{n}} = \sqrt{\frac{0.6 \times 0.4}{100}} \approx 0.0490$.
- 95% CI: $0.60 \pm 1.96(0.0490) = [0.504, \; 0.696]$.

---

### Type 2: Boundary MLE Where Derivatives Fail ($\operatorname{Unif}(0, \theta)$)
**Problem:** Let $X_1, \dots, X_n \stackrel{\text{i.i.d.}}{\sim} \operatorname{Unif}(0, \theta)$. Find $\hat{\theta}_{\text{MoM}}$ and $\hat{\theta}_{\text{MLE}}$.

**Solution:**
- **MoM:** $\mathbb{E}[X] = \theta/2 = \bar{X}_n \implies \hat{\theta}_{\text{MoM}} = 2 \bar{X}_n$.
- **MLE:** $\mathcal{L}_n(\theta) = \frac{1}{\theta^n} \prod_{i=1}^n I(0 \le X_i \le \theta) = \frac{1}{\theta^n} I(\theta \ge X_{(n)})$.
  Setting $\ell'(\theta) = 0$ fails! Because $\theta^{-n}$ is strictly decreasing, maximize it by making $\theta$ as **small** as allowed by $\theta \ge X_{(n)}$:

$$
\hat{\theta}_{\text{MLE}} = X_{(n)} = \max_i X_i
$$
