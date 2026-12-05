# Chapter 10: Hypothesis Testing, $p$-Values & Multiple Testing

> **Reference:** Wasserman, *All of Statistics*, Ch. 10  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch10_testing_fdr.py](ch10_testing_fdr.py)

---

## 10.1 The Hypothesis Testing Framework

### Beginner's Intuition: Innocent Until Proven Guilty
- **Null Hypothesis ($H_0$):** The default/status-quo claim (e.g., $\theta = \theta_0$, *"the new drug has zero effect"*).
- **Alternative Hypothesis ($H_1$):** What we want evidence for ($\theta \neq \theta_0$).
- **Type I Error (False Positive):** Rejecting $H_0$ when $H_0$ is true; capped at significance level $\alpha$ (e.g. $0.05$).
- **Type II Error ($\beta$, False Negative):** Failing to reject $H_0$ when $H_1$ is true. **Power** $= 1 - \beta = P(\text{Reject } H_0 \mid H_1)$.

---

## 10.2 Three Major Tests & $p$-Values

1. **Wald Test (1 parameter):** $W = \frac{\hat{\theta} - \theta_0}{\widehat{\operatorname{se}}(\hat{\theta})} \xrightarrow{d} \mathcal{N}(0, 1)$ under $H_0$. Reject when $|W| > z_{\alpha/2}$.
2. **Likelihood Ratio Test (LRT / Wilks' Theorem):** Compare unconstrained MLE $\hat{\theta}$ vs. constrained MLE $\hat{\theta}_0$ under $H_0$:

$$
\lambda = 2 \log \frac{\mathcal{L}(\hat{\theta})}{\mathcal{L}(\hat{\theta}_0)} = 2\big(\ell(\hat{\theta}) - \ell(\hat{\theta}_0)\big) \xrightarrow{d} \chi_r^2
$$

   where $r$ is the number of parameters constrained by $H_0$.
3. **Permutation Test (Nonparametric):** Randomly shuffle group labels $B$ times to build the exact null distribution of $\bar{X} - \bar{Y}$ without assuming Normality!
4. **$p$-Value:** The probability (assuming $H_0$ is true!) of seeing a test statistic at least as extreme as the observed one. *(Warning: $p = 0.03$ is **NOT** $P(H_0 \text{ is true}) = 0.03$!)*

---

## 10.3 Multiple Testing: Bonferroni vs. Benjamini–Hochberg (FDR)

If you run $m = 10{,}000$ A/B tests or gene tests at $\alpha = 0.05$ when **all** nulls are true, you will get $500$ false positives by pure luck!
- **Bonferroni (Controls Family-Wise Error Rate $\text{FWER} \le \alpha$):** Reject $H_{0i}$ only if $p_i \le \frac{\alpha}{m}$. Very conservative (low power!).
- **Benjamini–Hochberg (Controls False Discovery Rate $\text{FDR} \le \alpha$):**
  1. Sort $p$-values: $p_{(1)} \le p_{(2)} \le \dots \le p_{(m)}$.
  2. Find the largest $k$ such that $p_{(k)} \le \frac{k}{m} \alpha$.
  3. Reject $H_{0(1)}, \dots, H_{0(k)}$!

---

## 10.4 Step-by-Step "Trivial" Details Explained

- **Why is the $p$-value distributed $\operatorname{Unif}(0, 1)$ when $H_0$ is true?**
  Suppose larger test statistic $T$ means stronger evidence against $H_0$, and $T$ has continuous CDF $F_0$ under $H_0$. Then $p\text{-value} = P_{H_0}(T_{\text{new}} \ge T_{\text{obs}}) = 1 - F_0(T_{\text{obs}})$. By Universality of the Uniform (Stat 110 Ch. 5!), $F_0(T_{\text{obs}}) \sim \operatorname{Unif}(0, 1)$, so $1 - F_0(T_{\text{obs}}) \sim \operatorname{Unif}(0, 1)$!
- **Why does $p = 0.03$ NOT mean $P(H_0 \text{ is true}) = 0.03$?**
  $p$-value is $P(\text{data this extreme} \mid H_0 \text{ is true})$. Confusing $P(\text{Data} \mid H_0)$ with $P(H_0 \mid \text{Data})$ is the **Prosecutor's Fallacy** (you need Bayes' Rule and the prior $P(H_0)$ to flip the conditional!).
