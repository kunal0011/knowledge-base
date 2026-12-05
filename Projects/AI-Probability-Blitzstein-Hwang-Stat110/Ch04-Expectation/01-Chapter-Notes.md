# Chapter 4: Expectation

> **Reference:** Blitzstein & Hwang, *Introduction to Probability*, Ch. 4  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch04_expectation.py](ch04_expectation.py)

---

## 4.1 Expected Value & Linearity of Expectation

### Beginner's Intuition: Center of Mass
The **expected value** (mean) of a discrete RV $X$ is the weighted average of its values:

$$
\mathbb{E}[X] = \sum_{x} x \, P(X = x)
$$

Think of placing weights $P(X = x)$ along a number line — $\mathbb{E}[X]$ is the **balance point**!

### The Superpower: Linearity of Expectation
For **ANY** two RVs $X$ and $Y$ — **even if they are wildly dependent!** — and constants $a, b$:

$$
\mathbb{E}[a X + b Y] = a \mathbb{E}[X] + b \mathbb{E}[Y]
$$

**Why does this work even for dependent RVs?** Because expectation is a sum over outcomes, and summation is linear! You do *not* need independence for $\mathbb{E}[X + Y] = \mathbb{E}[X] + \mathbb{E}[Y]$ (though you *do* need independence for $\mathbb{E}[XY] = \mathbb{E}[X]\mathbb{E}[Y]$!).

---

## 4.2 Indicator Random Variables (The #1 Problem-Solving Tool)

For any event $A$, define its **Indicator RV**:

$$
I_A = \begin{cases} 1 & \text{if } A \text{ occurs} \\ 0 & \text{otherwise} \end{cases}
$$

**The Fundamental Bridge:**

$$
\mathbb{E}[I_A] = 1 \cdot P(A) + 0 \cdot P(A^c) = P(A)
$$

To find the expected *count* of events $X = I_1 + I_2 + \dots + I_n$, just sum their individual probabilities $\sum P(A_i)$ — **ignoring all dependencies between them!**

---

## 4.3 Geometric, Negative Binomial & Poisson Distributions

| Distribution | Notation | Story | PMF | Mean $\mathbb{E}[X]$ | Variance $\operatorname{Var}(X)$ |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **Geometric** | $\operatorname{Geom}(p)$ | Failures *before* 1st Success | $q^k p$ ($k \ge 0$, $q=1-p$) | $\frac{q}{p}$ | $\frac{q}{p^2}$ |
| **First Success** | $\operatorname{FS}(p)$ | Total trials *including* 1st Success | $q^{k-1} p$ ($k \ge 1$) | $\frac{1}{p}$ | $\frac{q}{p^2}$ |
| **Negative Binomial** | $\operatorname{NBin}(r, p)$ | Failures before $r$-th Success | $\binom{k+r-1}{r-1} p^r q^k$ ($k \ge 0$) | $\frac{rq}{p}$ | $\frac{rq}{p^2}$ |
| **Poisson** | $\operatorname{Pois}(\lambda)$ | Rare events at average rate $\lambda$ | $\frac{e^{-\lambda} \lambda^k}{k!}$ ($k \ge 0$) | $\lambda$ | $\lambda$ |

- **Poisson Paradigm:** When you have many ($n$ large) rare ($p$ small) trials, $\operatorname{Bin}(n, p) \approx \operatorname{Pois}(\lambda)$ with $\lambda = np$ — *even if the trials are weakly dependent*!
- **Sum of Independent Poissons:** $X \sim \operatorname{Pois}(\lambda_1), Y \sim \operatorname{Pois}(\lambda_2) \implies X + Y \sim \operatorname{Pois}(\lambda_1 + \lambda_2)$.

---

## 4.4 LOTUS & Variance

### Law of the Unconscious Statistician (LOTUS)
To find $\mathbb{E}[g(X)]$, you do **not** need to find the distribution of $Y = g(X)$ first! Just plug $g(x)$ into the PMF of $X$:

$$
\mathbb{E}[g(X)] = \sum_{x} g(x) \, P(X = x)
$$

### Variance & Standard Deviation
Variance measures spread around the mean:

$$
\operatorname{Var}(X) = \mathbb{E}[(X - \mathbb{E}[X])^2] = \mathbb{E}[X^2] - (\mathbb{E}[X])^2, \qquad \operatorname{SD}(X) = \sqrt{\operatorname{Var}(X)}
$$

- **Scaling:** $\operatorname{Var}(aX + b) = a^2 \operatorname{Var}(X)$ (shifting by $b$ doesn't change spread!).
- **Sums:** $\operatorname{Var}(X + Y) = \operatorname{Var}(X) + \operatorname{Var}(Y)$ **only if $X, Y$ are uncorrelated/independent**! (Unlike expectation, variance is *not* linear for dependent RVs.)

---

## 4.5 Step-by-Step "Trivial" Details Explained

- **Why does $\mathbb{E}[X + Y] = \mathbb{E}[X] + \mathbb{E}[Y]$ hold *even when $X$ and $Y$ are dependent*?**
  Write out the definition over all sample space outcomes $\omega \in S$:

$$
\mathbb{E}[X + Y] = \sum_{\omega \in S} (X(\omega) + Y(\omega)) P(\{\omega\}) = \sum_{\omega \in S} X(\omega) P(\{\omega\}) + \sum_{\omega \in S} Y(\omega) P(\{\omega\}) = \mathbb{E}[X] + \mathbb{E}[Y]
$$

  Nowhere in that algebra did we ever need $P(X=x, Y=y) = P(X=x)P(Y=y)$!
- **Step-by-step proof of $\operatorname{Var}(X) = \mathbb{E}[X^2] - (\mathbb{E}[X])^2$:**
  Let $\mu = \mathbb{E}[X]$ (a constant!). Expand $(X - \mu)^2 = X^2 - 2\mu X + \mu^2$ and take $\mathbb{E}[\cdot]$:

$$
\operatorname{Var}(X) = \mathbb{E}[X^2] - 2\mu \underbrace{\mathbb{E}[X]}_{\mu} + \mu^2 = \mathbb{E}[X^2] - 2\mu^2 + \mu^2 = \mathbb{E}[X^2] - \mu^2
$$

- **Why does $+b$ disappear in $\operatorname{Var}(aX + b) = a^2 \operatorname{Var}(X)$?**
  The mean of $aX + b$ is $a\mu + b$. When you subtract the mean, $(aX + b) - (a\mu + b) = a(X - \mu)$ — the $+b$ cancels out completely! Squaring gives $a^2 (X - \mu)^2$, so $\operatorname{Var}(aX + b) = a^2 \operatorname{Var}(X)$.
