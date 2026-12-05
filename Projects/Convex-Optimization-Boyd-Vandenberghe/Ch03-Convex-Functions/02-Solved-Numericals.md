# Chapter 3: Solved Numericals

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch03_convex_functions.py](ch03_convex_functions.py)

---

### Type 1: Proving Convexity via Hessian $\nabla^2 f \succeq 0$
**Problem:** Check convexity of $f(x_1, x_2) = x_1^2 + 2x_1 x_2 + 5 x_2^2 - 3x_1 + 7$ and $g(x_1, x_2) = x_1 x_2$ on $\mathbb{R}^2$.

**Solution:**
- For $f$: $\nabla^2 f = \begin{bmatrix} 2 & 2 \\ 2 & 10 \end{bmatrix}$. Leading minors: $2 > 0$ and $\det = 20 - 4 = 16 > 0 \implies \nabla^2 f \succ 0 \implies$ **strictly convex**!
- For $g$: $\nabla^2 g = \begin{bmatrix} 0 & 1 \\ 1 & 0 \end{bmatrix}$ has eigenvalues $+1$ and $-1$ (**indefinite**!) $\implies$ **neither convex nor concave**!

---

### Type 2: Computing Fenchel Conjugate $f^*(y)$
**Problem:** Compute $f^*(y)$ for (a) $f(x) = \frac{1}{2} x^\top Q x$ ($Q \succ 0$) and (b) negative entropy $f(x) = \sum_{i=1}^n x_i \log x_i$ on the probability simplex $\{x \ge 0, \mathbf{1}^\top x = 1\}$.

**Solution:**
- **(a)** Maximize $y^\top x - \frac{1}{2} x^\top Q x$: gradient $y - Qx = 0 \implies x^* = Q^{-1} y$.
  Substitute back: $f^*(y) = y^\top Q^{-1} y - \frac{1}{2} y^\top Q^{-1} y = \frac{1}{2} y^\top Q^{-1} y$.
- **(b)** Maximize $y^\top x - \sum x_i \log x_i$ s.t. $\sum x_i = 1$: Lagrangian gives $x_i^* = \frac{e^{y_i}}{\sum_j e^{y_j}}$ (softmax!), and plugging $x^*$ in yields $f^*(y) = \log \sum_{i=1}^n e^{y_i}$ (log-sum-exp!).
