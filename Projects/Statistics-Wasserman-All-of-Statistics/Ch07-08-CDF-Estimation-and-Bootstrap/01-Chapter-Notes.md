# Chapters 7–8: Estimating the CDF & The Bootstrap

> **Reference:** Wasserman, *All of Statistics*, Ch. 7–8  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch07_08_bootstrap.py](ch07_08_bootstrap.py)

---

## 1. Empirical CDF & DKW Inequality (Chapter 7)

Given i.i.d. $X_1, \dots, X_n \sim F$, the **Empirical Distribution Function (ECDF)** puts mass $1/n$ at each observed data point:

$$
\hat{F}_n(x) = \frac{1}{n} \sum_{i=1}^n I(X_i \le x)
$$

### Dvoretzky–Kiefer–Wolfowitz (DKW) Inequality
How close is the entire curve $\hat{F}_n$ to the true $F$?

$$
P\!\left(\sup_{x \in \mathbb{R}} |\hat{F}_n(x) - F(x)| > \epsilon\right) \le 2 e^{-2 n \epsilon^2}
$$

Setting $\epsilon_n = \sqrt{\frac{1}{2n}\ln\frac{2}{\alpha}}$ gives a **distribution-free $1 - \alpha$ simultaneous confidence band** $[L(x), U(x)]$ around $F(x)$:

$$
L(x) = \max(\hat{F}_n(x) - \epsilon_n, 0), \qquad U(x) = \min(\hat{F}_n(x) + \epsilon_n, 1)
$$

---

## 2. The Bootstrap (Chapter 8)

### Beginner's Intuition: How Do You Estimate Uncertainty When Formulas Are Too Hard?
Suppose you compute a complicated statistic $T_n = g(X_1, \dots, X_n)$ (like the **sample median** or **90th percentile**). You want $\operatorname{Var}_F(T_n)$, which depends on the unknown $F$!
**Efron's Bootstrap Idea:** We don't have $F$, but we *do* have $\hat{F}_n$ (the data itself!).
1. Replace the unknown world $F$ with the empirical world $\hat{F}_n$.
2. Draw $B$ **bootstrap samples** $X_1^*, \dots, X_n^* \stackrel{\text{i.i.d.}}{\sim} \hat{F}_n$ (meaning: sample $n$ points **with replacement** from the original $n$ data points!).
3. Compute $T_{n, b}^*$ on each bootstrap sample ($b = 1, \dots, B$).

### Three Bootstrap Confidence Intervals
- **Normal Interval:** $T_n \pm z_{\alpha/2} \widehat{\operatorname{se}}_{\text{boot}}$ (assumes $T_n$ is roughly Normal).
- **Percentile Interval:** $[\theta^*_{\alpha/2}, \, \theta^*_{1 - \alpha/2}]$ (just take the $\alpha/2$ and $1 - \alpha/2$ quantiles of the bootstrap replicates!).
- **Pivotal Interval:** $[2 T_n - \theta^*_{1 - \alpha/2}, \; 2 T_n - \theta^*_{\alpha/2}]$ (reflects the bootstrap distribution around $T_n$ so skewness is handled accurately!).

---

## 3. Step-by-Step "Trivial" Details Explained

- **Why is $\mathbb{E}[\hat{F}_n(x)] = F(x)$ and $\operatorname{Var}(\hat{F}_n(x)) = \frac{F(x)(1-F(x))}{n}$?**
  For any fixed $x$, each indicator $I(X_i \le x)$ is a $\operatorname{Bern}(p)$ RV with $p = P(X_i \le x) = F(x)$!
  So $n \hat{F}_n(x) \sim \operatorname{Bin}(n, F(x))$, which immediately gives mean $F(x)$ and variance $\frac{F(x)(1 - F(x))}{n}$.
- **Why does the Pivotal Bootstrap CI *flip* the quantiles $[2 T_n - \theta^*_{1-\alpha/2}, \; 2 T_n - \theta^*_{\alpha/2}]$?**
  We want the distribution of $R_n = \hat{\theta}_n - \theta$. Let $H(r) = P(\hat{\theta}_n - \theta \le r)$. Then $P(a \le \hat{\theta}_n - \theta \le b) = 1 - \alpha \iff$ $\theta \in [\hat{\theta}_n - b, \, \hat{\theta}_n - a]$.
  In the bootstrap world, $R_n^* = \hat{\theta}_n^* - \hat{\theta}_n$ approximates $R_n$, so its $\alpha/2$ and $1 - \alpha/2$ quantiles are $a^* = \theta^*_{\alpha/2} - \hat{\theta}_n$ and $b^* = \theta^*_{1-\alpha/2} - \hat{\theta}_n$. Plugging them into $[\hat{\theta}_n - b^*, \, \hat{\theta}_n - a^*]$ gives $[2\hat{\theta}_n - \theta^*_{1-\alpha/2}, \, 2\hat{\theta}_n - \theta^*_{\alpha/2}]$!
