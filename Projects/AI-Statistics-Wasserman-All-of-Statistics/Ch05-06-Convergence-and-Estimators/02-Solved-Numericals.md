# Chapters 5–6: Solved Numericals

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch05_06_convergence.py](ch05_06_convergence.py)

---

### Type 1: Delta Method for Nonlinear Functions of $\bar{X}_n$
**Problem:** Let $X_1, \dots, X_n \stackrel{\text{i.i.d.}}{\sim} \operatorname{Expo}(\lambda)$ ($\mu = 1/\lambda$, $\sigma^2 = 1/\lambda^2$). Find the asymptotic distribution of $\hat{\lambda}_n = \frac{1}{\bar{X}_n}$ via the Delta Method.

**Solution:**
By CLT, $\sqrt{n}(\bar{X}_n - \mu) \xrightarrow{d} \mathcal{N}(0, 1/\lambda^2)$.
Apply $g(u) = \frac{1}{u}$, which has $g'(u) = -\frac{1}{u^2} \implies g'(\mu) = g'(1/\lambda) = -\lambda^2$.
By the Delta Method, variance is multiplied by $[g'(\mu)]^2 = \lambda^4$:

$$
\sqrt{n}\left(\frac{1}{\bar{X}_n} - \lambda\right) \xrightarrow{d} \mathcal{N}\!\left(0, \; \lambda^4 \cdot \frac{1}{\lambda^2}\right) = \mathcal{N}(0, \lambda^2)
$$

So $\operatorname{se}(\hat{\lambda}_n) \approx \frac{\hat{\lambda}_n}{\sqrt{n}}$!

---

### Type 2: Bias–Variance Tradeoff (MLE Variance vs. Unbiased $s^2$)
**Problem:** For $X_1, \dots, X_n \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(\mu, \sigma^2)$, compare the MSE of $\hat{\sigma}_{\text{MLE}}^2 = \frac{1}{n}\sum (X_i - \bar{X})^2$ vs. $S^2 = \frac{1}{n-1}\sum (X_i - \bar{X})^2$.

**Solution:**
Recall $\frac{(n-1)S^2}{\sigma^2} \sim \chi_{n-1}^2$, which has mean $n-1$ and variance $2(n-1)$:
- **$S^2$:** $\operatorname{bias}(S^2) = 0$, $\operatorname{Var}(S^2) = \frac{2\sigma^4}{n-1} \implies \operatorname{MSE}(S^2) = \frac{2\sigma^4}{n-1}$.
- **$\hat{\sigma}_{\text{MLE}}^2 = \frac{n-1}{n} S^2$:** $\mathbb{E}[\hat{\sigma}_{\text{MLE}}^2] = \frac{n-1}{n}\sigma^2 \implies \operatorname{bias} = -\frac{\sigma^2}{n}$, $\operatorname{Var} = \frac{2(n-1)\sigma^4}{n^2}$.
  $\operatorname{MSE}(\hat{\sigma}_{\text{MLE}}^2) = \frac{\sigma^4}{n^2} + \frac{2(n-1)\sigma^4}{n^2} = \frac{2n - 1}{n^2} \sigma^4 < \frac{2\sigma^4}{n-1}$!
The biased MLE actually has **strictly lower MSE** than unbiased $S^2$!
