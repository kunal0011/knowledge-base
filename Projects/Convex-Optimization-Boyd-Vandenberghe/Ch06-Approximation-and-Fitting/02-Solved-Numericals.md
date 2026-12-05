# Chapter 6: Solved Numericals

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch06_approximation.py](ch06_approximation.py)

---

### Type 1: 1D $\ell_1$ vs. $\ell_2$ vs. $\ell_\infty$ Location Estimate
**Problem:** Find $x \in \mathbb{R}$ minimizing $\|x\mathbf{1} - b\|_p$ for $b = [1, 2, 3, 4, 100]^\top$ (notice the outlier $100$!) for $p = 2, 1, \infty$.

**Solution:**
- **$p = 2$ (Mean):** $x_2^* = \frac{1 + 2 + 3 + 4 + 100}{5} = \frac{110}{5} = 22$ (pulled far away by $100$!).
- **$p = 1$ (Median):** $x_1^* = 3$ (completely unaffected by $100$!).
- **$p = \infty$ (Midrange):** $x_\infty^* = \frac{\min(b) + \max(b)}{2} = \frac{1 + 100}{2} = 50.5$.

---

### Type 2: Soft Thresholding (1D Lasso Exact Solution)
**Problem:** Minimize $f(x) = \frac{1}{2}(x - 5)^2 + \lambda |x|$ for (a) $\lambda = 2$ and (b) $\lambda = 7$.

**Solution:**
Using $x^* = \operatorname{sign}(5)\max(|5| - \lambda, 0)$:
- **(a) $\lambda = 2$:** $x^* = 5 - 2 = 3$.
- **(b) $\lambda = 7$:** $|5| \le 7 \implies x^* = 0$ (exact sparsity!).
