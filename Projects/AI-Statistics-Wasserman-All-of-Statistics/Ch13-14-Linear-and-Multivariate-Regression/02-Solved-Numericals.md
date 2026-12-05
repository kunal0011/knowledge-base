# Chapters 13–14: Solved Numericals

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch13_14_regression.py](ch13_14_regression.py)

---

### Type 1: Hat Matrix $H$, Leverage $H_{ii}$ & Exact LOOCV Shortcut
**Problem:** Fit $Y = \beta_0 + \beta_1 x$ to $(1, 2), (2, 3), (3, 7)$. Compute $\hat{\beta}$, Hat matrix diagonal $H_{ii}$, and exact LOOCV MSE without refitting 3 times!

**Solution:**
$X = \begin{bmatrix} 1 & 1 \\ 1 & 2 \\ 1 & 3 \end{bmatrix}, Y = \begin{bmatrix} 2 \\ 3 \\ 7 \end{bmatrix}$.
- $X^\top X = \begin{bmatrix} 3 & 6 \\ 6 & 14 \end{bmatrix}$, $(X^\top X)^{-1} = \frac{1}{6}\begin{bmatrix} 14 & -6 \\ -6 & 3 \end{bmatrix}$, $X^\top Y = \begin{bmatrix} 12 \\ 29 \end{bmatrix}$.
- $\hat{\beta} = \frac{1}{6}\begin{bmatrix} 168 - 174 \\ -72 + 87 \end{bmatrix} = \begin{bmatrix} -1 \\ 2.5 \end{bmatrix} \implies \hat{Y} = [1.5, 4.0, 6.5]^\top$.
- Residuals $e = Y - \hat{Y} = [0.5, -1.0, 0.5]^\top$.
- Leverage $H_{ii} = \text{diag}(X(X^\top X)^{-1}X^\top) = [5/6, \; 1/3, \; 5/6]$.
- LOOCV MSE: $\frac{1}{3}\left[ \left(\frac{0.5}{1/6}\right)^2 + \left(\frac{-1.0}{2/3}\right)^2 + \left(\frac{0.5}{1/6}\right)^2 \right] = \frac{1}{3}[9 + 2.25 + 9] = 6.75$.

---

### Type 2: AIC vs. BIC Model Selection
**Problem:** A model with $n = 100$ samples and $p = 5$ parameters has log-likelihood $\ell(\hat{\beta}) = -120$. Compute $\text{AIC} = -2\ell + 2p$ and $\text{BIC} = -2\ell + p\ln n$.

**Solution:**
- $\text{AIC} = 240 + 2(5) = 250$.
- $\text{BIC} = 240 + 5 \ln(100) \approx 240 + 5(4.605) = 263.03$.
