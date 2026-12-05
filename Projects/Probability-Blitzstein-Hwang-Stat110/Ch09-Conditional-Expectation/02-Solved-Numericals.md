# Chapter 9: Solved Numericals (All Problem Varieties)

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch09_cond_exp.py](ch09_cond_exp.py)

---

### Type 1: Random Sum of Random Variables (Adam's & Eve's Laws)
**Problem:** A store gets $N \sim \operatorname{Pois}(\lambda = 10)$ customers per hour. Each customer spends $X_i \stackrel{\text{i.i.d.}}{\sim} \operatorname{Expo}(1/5)$ (mean $\$5$, variance $\$25$), independent of $N$. Find $\mathbb{E}[S]$ and $\operatorname{Var}(S)$ for total revenue $S = \sum_{i=1}^N X_i$.

**Solution:**
Given $N = n$, $\mathbb{E}[S \mid N = n] = n \mu_X = 5n$ and $\operatorname{Var}(S \mid N = n) = n \sigma_X^2 = 25n$.
1. **Adam's Law:** $\mathbb{E}[S] = \mathbb{E}[5N] = 5 \mathbb{E}[N] = 5(10) = 50$.
2. **Eve's Law:**

$$
\operatorname{Var}(S) = \mathbb{E}[25N] + \operatorname{Var}(5N) = 25(10) + 25 \operatorname{Var}(N) = 250 + 25(10) = 500
$$

---

### Type 2: Beta-Binomial Hierarchical Model
**Problem:** Draw $p \sim \operatorname{Beta}(a, b)$, then flip a $p$-coin $n$ times: $X \mid p \sim \operatorname{Bin}(n, p)$. Find $\mathbb{E}[X]$ and $\operatorname{Var}(X)$.

**Solution:**
Recall $\mathbb{E}[p] = \frac{a}{a+b}$, $\operatorname{Var}(p) = \frac{ab}{(a+b)^2(a+b+1)}$, and $\mathbb{E}[p(1-p)] = \mathbb{E}[p] - \mathbb{E}[p^2] = \frac{ab}{(a+b)(a+b+1)}$.
- **Adam's Law:** $\mathbb{E}[X] = \mathbb{E}[np] = \frac{na}{a+b}$.
- **Eve's Law:**

$$
\operatorname{Var}(X) = \mathbb{E}[np(1-p)] + \operatorname{Var}(np) = \frac{nab}{(a+b)(a+b+1)} + \frac{n^2 ab}{(a+b)^2(a+b+1)} = \frac{nab(a+b+n)}{(a+b)^2(a+b+1)}
$$

---

### Type 3: Two-Envelopes / Conditional Expectation on Intervals
**Problem:** Let $X \sim \operatorname{Unif}(0, 1)$, and given $X = x$, $Y \mid X = x \sim \operatorname{Unif}(0, x)$. Find $\mathbb{E}[Y]$ and $\operatorname{Var}(Y)$.

**Solution:**
Here $\mathbb{E}[Y \mid X] = \frac{X}{2}$ and $\operatorname{Var}(Y \mid X) = \frac{X^2}{12}$.
- **Adam's Law:** $\mathbb{E}[Y] = \mathbb{E}[X/2] = \frac{1}{4}$.
- **Eve's Law:** $\mathbb{E}[X^2] = \frac{1}{3}$, $\operatorname{Var}(X) = \frac{1}{12}$, so:

$$
\operatorname{Var}(Y) = \frac{\mathbb{E}[X^2]}{12} + \frac{\operatorname{Var}(X)}{4} = \frac{1}{36} + \frac{1}{48} = \frac{7}{144}
$$
