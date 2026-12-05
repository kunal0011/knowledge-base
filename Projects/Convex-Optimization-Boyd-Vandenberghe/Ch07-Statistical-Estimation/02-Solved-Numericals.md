# Chapter 7: Solved Numericals

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch07_estimation.py](ch07_estimation.py)

---

### Type 1: Maximum Entropy Distribution on $\{1, 2, 3\}$
**Problem:** Find $p = (p_1, p_2, p_3)$ maximizing $-\sum_{i=1}^3 p_i \ln p_i$ subject to $p_1 + p_2 + p_3 = 1$ and $\mathbb{E}[X] = 1 p_1 + 2 p_2 + 3 p_3 = 2$.

**Solution:**
By symmetry around $2$, $p_1 = p_3$ and $p_2 = 1/3$? Let's check with Lagrangian:
$L = \sum p_i \ln p_i + \nu(\sum p_i - 1) + \lambda(\sum i p_i - 2) \implies \ln p_i + 1 + \nu + \lambda i = 0 \implies p_i^* = c r^i$ where $r = e^{-\lambda}$.
Using $\mathbb{E}[X] = 2$: $1(p_1) + 2(p_2) + 3(p_3) = 2(p_1 + p_2 + p_3) \implies p_1 = p_3 \implies r = 1 \implies p^* = [1/3, \, 1/3, \, 1/3]$ (Uniform!).
*(If $\mathbb{E}[X] = 2.5$ instead, $p_i^*$ becomes a tilted Geometric/Exponential distribution $c r^i$ with $r > 1$!)*

---

### Type 2: Logistic Regression Gradient & Hessian
**Problem:** For 1D logistic regression loss $\ell(w) = \sum_{i=1}^n [\ln(1 + e^{w x_i}) - y_i w x_i]$, compute $\ell'(w)$ and $\ell''(w)$ at $w = 0$ for $(x_1, y_1) = (-1, 0), (x_2, y_2) = (2, 1)$.

**Solution:**
Let $p_i = \sigma(w x_i) = \frac{1}{1 + e^{-w x_i}}$. Then $\ell'(w) = \sum (p_i - y_i) x_i$ and $\ell''(w) = \sum p_i(1 - p_i) x_i^2 > 0$.
At $w = 0$: $p_1 = p_2 = 0.5$:
- $\ell'(0) = (0.5 - 0)(-1) + (0.5 - 1)(2) = -0.5 - 1.0 = -1.5$.
- $\ell''(0) = 0.25(-1)^2 + 0.25(2)^2 = 0.25 + 1.0 = 1.25 > 0$.
One Newton step from $w = 0$: $w_1 = 0 - \frac{-1.5}{1.25} = 1.2$.
