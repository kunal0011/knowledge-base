# Chapters 11–12: Large Deviations, Sanov's Theorem & Maximum Entropy

> **Reference:** Cover & Thomas, *Elements of Information Theory*, Ch. 11–12  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch11_12_sanov_maxent.py](ch11_12_sanov_maxent.py)

---

## 1. Method of Types & Sanov's Theorem (Chapter 11)

- **Type ($P_{x^n}$):** Empirical histogram of sequence $x^n$. Probability of $x^n$ under i.i.d. $Q$ is **exact**:

$$
Q^n(x^n) = 2^{-n\big(H(P_{x^n}) + D(P_{x^n} \| Q)\big)}
$$

- **Sanov's Theorem (Rare Event Probability):** What is the chance that $n$ i.i.d. draws from $Q$ look like an unusual empirical distribution inside set $E$?

$$
Q^n(E) \doteq 2^{-n D(P^* \| Q)}, \qquad P^* = \arg\min_{P \in E} D(P \| Q)
$$

  $P^*$ is the **Information Projection ($I$-projection)** of $Q$ onto $E$!
- **Pythagorean Theorem for KL Divergence:** If $E$ is convex and $P^*$ is the $I$-projection of $Q$ onto $E$, then for every $P \in E$:

$$
D(P \| Q) \ge D(P \| P^*) + D(P^* \| Q)
$$

*(KL behaves like squared Euclidean distance!)*

---

## 2. Maximum Entropy Principle (Chapter 12)

Maximize $H(p)$ (or minimize $D(p \| u)$ from uniform $u$) subject to moment constraints $\sum p(x) r_i(x) = \alpha_i$:
The **unique** Maximum Entropy distribution is the **Gibbs / Exponential Family** distribution:

$$
p^*(x) = \frac{1}{Z(\lambda)} \exp\!\left( \sum_{i=1}^k \lambda_i r_i(x) \right)
$$

**Examples:**
- Support $[a, b]$, no moment constraints $\implies$ **Uniform**
- Support $[0, \infty)$, fixed mean $\mu \implies$ **Exponential**
- Support $(-\infty, \infty)$, fixed mean $\mu$ and variance $\sigma^2 \implies$ **Gaussian**

---

## 3. Step-by-Step "Trivial" Details Explained

- **Why does $Q^n(x^n) = 2^{-n(H(P) + D(P \| Q))}$ hold?**
  Let $n_a = n P(a)$ be the count of symbol $a$ in $x^n$. Then:

$$
\log_2 Q^n(x^n) = \sum_{a} n P(a) \log_2 Q(a) = -n \sum_a P(a) \log_2 \frac{1}{Q(a)} = -n \big(H(P) + D(P \| Q)\big)
$$
