# Chapter 3: Random Variables and PMFs

> **Reference:** Blitzstein & Hwang, *Introduction to Probability*, Ch. 3  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch03_discrete_rvs.py](ch03_discrete_rvs.py)

---

## 3.1 What Is a Random Variable (RV)?

### Beginner's Intuition: A Numerical Summary of an Experiment
A **Random Variable** $X$ is not "a variable that is random" — mathematically, it is a **function** $X : S \to \mathbb{R}$ that assigns a number to every outcome in the sample space!
- Example: Toss 3 coins ($S = \{HHH, HHT, \dots, TTT\}$). Define $X = \text{number of heads}$. Then $X(HTH) = 2$.

### PMF vs. CDF
- **Probability Mass Function (PMF):** $p_X(x) = P(X = x)$ (for discrete RVs). Must satisfy $p_X(x) \ge 0$ and $\sum_x p_X(x) = 1$.
- **Cumulative Distribution Function (CDF):** $F_X(x) = P(X \le x)$ (defined for **all** RVs — discrete, continuous, or mixed!). Always non-decreasing, right-continuous, with $F_X(-\infty) = 0$ and $F_X(+\infty) = 1$.

---

## 3.2 Three Foundational Discrete Distributions

| Distribution | Notation | Story (How It Arises) | PMF $P(X = k)$ |
| :--- | :---: | :--- | :--- |
| **Bernoulli** | $\operatorname{Bern}(p)$ | 1 coin flip with prob $p$ of Heads ($1$ or $0$) | $p^k (1-p)^{1-k}$ for $k \in \{0, 1\}$ |
| **Binomial** | $\operatorname{Bin}(n, p)$ | Number of Heads in $n$ **independent** $\operatorname{Bern}(p)$ flips | $\binom{n}{k} p^k (1-p)^{n-k}$ ($0 \le k \le n$) |
| **Hypergeometric** | $\operatorname{HGeom}(w, b, n)$ | Number of white balls in $n$ draws **without replacement** from $w$ white, $b$ black | $\frac{\binom{w}{k}\binom{b}{n-k}}{\binom{w+b}{n}}$ |

### Binomial vs. Hypergeometric: The Crucial Difference
- **Binomial:** Draws are **with replacement** (independent trials, $p$ stays constant).
- **Hypergeometric:** Draws are **without replacement** (dependent trials! Yet if $w + b$ is huge compared to $n$, Hypergeometric approaches $\operatorname{Bin}(n, \frac{w}{w+b})$).

---

## 3.3 Functions & Independence of Random Variables

- **Function of an RV ($g(X)$):** If $Y = X^2$, then $P(Y = y) = \sum_{x : x^2 = y} P(X = x)$ (careful: both $+x$ and $-x$ map to $x^2$!).
- **Independent RVs:** $X$ and $Y$ are independent iff $P(X \le x, Y \le y) = P(X \le x)P(Y \le y)$ for all $x, y$ (for discrete RVs: $P(X = x, Y = y) = P(X = x)P(Y = y)$).
- **Sum of Independent Binomials:** If $X \sim \operatorname{Bin}(n, p)$ and $Y \sim \operatorname{Bin}(m, p)$ are independent (with the **same** $p$!), then by story proof ($n + m$ coin flips):

$$
X + Y \sim \operatorname{Bin}(n + m, p)
$$

---

## 3.4 Step-by-Step "Trivial" Details Explained

- **Why is a Random Variable a *function* and not a number?**
  Before you roll a die, the outcome $\omega \in \{1, \dots, 6\}$ hasn't happened yet. $X(\omega)$ is the rule that turns the outcome $\omega$ into a number (e.g. "payout $= 2\omega$"). Once $\omega$ is observed, $X(\omega)$ becomes a concrete number.
- **Why does $\binom{n}{k}$ appear in the Binomial PMF $\binom{n}{k} p^k (1-p)^{n-k}$?**
  Any *specific* sequence with $k$ Heads and $n - k$ Tails (like $HHTTT$) has probability $p^k (1 - p)^{n-k}$ by independence. How many different sequences have $k$ Heads and $n - k$ Tails? Choose which $k$ positions out of $n$ are Heads: $\binom{n}{k}$ disjoint sequences! Sum them up: $\binom{n}{k} p^k (1-p)^{n-k}$.
- **Why does the CDF use $\le$ ($P(X \le x)$) instead of $<$?**
  So that $F_X(x)$ is **right-continuous**: as $x$ approaches a jump (say $x = 2$) from the *right* ($2.01, 2.001 \to 2$), $F_X(x)$ includes $P(X = 2)$ and approaches $F_X(2)$ smoothly without a gap.
