# Chapter 6: Approximation and Fitting

> **Reference:** Boyd & Vandenberghe, *Convex Optimization*, Ch. 6  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch06_approximation.py](ch06_approximation.py)

---

## 6.1 Norm Approximation ($\ell_1$, $\ell_2$, $\ell_\infty$)

We want $Ax \approx b$ ($A \in \mathbb{R}^{m \times n}$, $m > n$), minimizing $\|Ax - b\|_p$. Changing the norm $p$ dramatically changes how residuals $r_i = (Ax - b)_i$ are treated:

| Norm | Formula | Behavior on Outliers | ML Equivalent |
| :--- | :---: | :--- | :--- |
| **$\ell_2$ (Euclidean)** | $\sqrt{\sum r_i^2}$ | Penalizes large residuals quadratically (sensitive to outliers) | Ordinary Least Squares |
| **$\ell_1$ (Manhattan)** | $\sum |r_i|$ | **Robust to outliers!** Median-like fit; many $r_i = 0$ exactly | Robust Regression / L1 Loss |
| **$\ell_\infty$ (Chebyshev)** | $\max_i |r_i|$ | Minimizes the **worst** single residual | Minimax / Adversarial Fit |

**Huber Penalty (Best of $\ell_2$ and $\ell_1$):** Quadratic $\frac{r^2}{2}$ for $|r| \le M$, linear $M(|r| - \frac{M}{2})$ for $|r| > M$ — smooth at $0$ and robust to outliers!

---

## 6.2 Least-Norm & Regularized Approximation (Ridge & Lasso)

- **Least-Norm Problem ($m < n$, underdetermined):** $\min \|x\|_2$ s.t. $Ax = b$. Solution: $x_{\text{ln}} = A^\top (A A^\top)^{-1} b$.
- **Tikhonov / Ridge ($\ell_2$ Regularization):** $\min \|Ax - b\|_2^2 + \lambda \|x\|_2^2 \implies x^* = (A^\top A + \lambda I)^{-1} A^\top b$. Shrinks all coordinates smoothly.
- **Lasso ($\ell_1$ Regularization):** $\min \|Ax - b\|_2^2 + \lambda \|x\|_1$. Produces **sparse** $x^*$ (many exact zeros!) because the $\ell_1$ ball has sharp corners on the coordinate axes!

---

## 6.3 Step-by-Step "Trivial" Details Explained

- **Why does $\ell_1$ regularization produce exact zeros while $\ell_2$ only shrinks values toward zero?**
  Look at the 1D derivative of $\frac{1}{2}(x - a)^2 + \lambda |x|$ vs. $\frac{1}{2}(x - a)^2 + \frac{\lambda}{2} x^2$:
  - For $\ell_2$: $x - a + \lambda x = 0 \implies x^* = \frac{a}{1 + \lambda}$ (only $0$ if $a = 0$!).
  - For $\ell_1$: at $x = 0$, the slope of $\lambda|x|$ jumps from $-\lambda$ to $+\lambda$! As long as $|a| \le \lambda$, the subgradient contains $0$, so **$x^* = 0$ exactly** (**Soft Thresholding**: $x^* = \operatorname{sign}(a)\max(|a| - \lambda, 0)$)!
