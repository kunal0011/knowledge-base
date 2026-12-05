# Chapters 1–3: Solved Numericals

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch01_03_shrinkage.py](ch01_03_shrinkage.py)

---

### Type 1: Ridge Shrinkage & Effective Degrees of Freedom via SVD
**Problem:** A centered design matrix $X$ has singular values $d_1 = 4, d_2 = 1$. With $\lambda = 3$, compute the shrinkage factors and effective degrees of freedom $\operatorname{df}(\lambda)$.

**Solution:**
- Shrinkage factors $\frac{d_j^2}{d_j^2 + \lambda}$:
  - $j = 1$: $\frac{16}{16 + 3} = \frac{16}{19} \approx 0.8421$.
  - $j = 2$: $\frac{1}{1 + 3} = \frac{1}{4} = 0.2500$ (low-variance direction shrunk by $75\%$!).
- Effective DoF: $\operatorname{df}(3) = 0.8421 + 0.2500 = 1.0921 < 2$.

---

### Type 2: Orthonormal Design — OLS vs. Ridge vs. Lasso
**Problem:** Suppose $X^\top X = I_2$ (orthonormal columns) and $X^\top y = [5, 1.5]^\top$. Compare $\hat{\beta}_{\text{OLS}}$, $\hat{\beta}_{\text{ridge}}$ ($\lambda = 1$), and $\hat{\beta}_{\text{lasso}}$ ($\lambda = 2$).

**Solution:**
- **OLS:** $\hat{\beta}_{\text{OLS}} = [5, 1.5]^\top$.
- **Ridge ($\lambda = 1$):** $\hat{\beta}_j = \frac{\hat{\beta}_{\text{OLS}, j}}{1 + \lambda} = [2.5, \; 0.75]^\top$.
- **Lasso ($\lambda = 2$):** Soft thresholding $\operatorname{sign}(\hat{\beta}_{\text{OLS}, j})\max(|\hat{\beta}_{\text{OLS}, j}| - \lambda, 0) = [3.0, \; 0.0]^\top$!
