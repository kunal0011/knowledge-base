# Chapter 11: Solved Numericals

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch11_bayesian.py](ch11_bayesian.py)

---

### Type 1: Beta–Binomial Posterior & Posterior Predictive
**Problem:** Prior $p \sim \operatorname{Beta}(2, 2)$. Flip coin $n = 6$ times, observe $X = 5$ heads. Find the posterior distribution of $p$, the posterior mean, and the predictive probability $P(X_{\text{next}} = 1 \mid X = 5)$.

**Solution:**
- Posterior: $p \mid (X = 5) \sim \operatorname{Beta}(2 + 5, \; 2 + 1) = \operatorname{Beta}(7, 3)$.
- Posterior mean: $\mathbb{E}[p \mid X = 5] = \frac{7}{7 + 3} = 0.70$.
- Posterior predictive: $P(X_{\text{next}} = 1 \mid X = 5) = \mathbb{E}[p \mid X = 5] = 0.70$!

---

### Type 2: Normal–Normal Precision Addition
**Problem:** Prior $\theta \sim \mathcal{N}(0, 4)$ ($\tau_0^2 = 4$). Observe $n = 8$ i.i.d. samples from $\mathcal{N}(\theta, 2)$ ($\sigma^2 = 2$) with $\bar{X} = 3$. Find the posterior $\mathcal{N}(\mu_n, \tau_n^2)$.

**Solution:**
- Prior precision $= \frac{1}{4} = 0.25$; data precision $= \frac{8}{2} = 4.0$.
- Posterior precision: $\frac{1}{\tau_n^2} = 0.25 + 4.0 = 4.25 = \frac{17}{4} \implies \tau_n^2 = \frac{4}{17} \approx 0.2353$.
- Posterior mean: $\mu_n = \frac{4}{17}\left(0 + 4.0 \times 3\right) = \frac{48}{17} \approx 2.8235$.
