# Chapters 1–3: Linear Models, Bias–Variance & Shrinkage (Ridge / Lasso)

> **Reference:** Hastie, Tibshirani, Friedman, *ESL*, Ch. 1–3  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch01_03_shrinkage.py](ch01_03_shrinkage.py)

---

## 1. Two Paradigms: Linear Models vs. $k$-Nearest Neighbors (Ch. 2)

- **Linear Model ($\hat{Y} = X^\top \hat{\beta}$):** Low variance, high structural bias (assumes global linearity).
- **$k$-Nearest Neighbors ($\hat{Y}(x) = \frac{1}{k}\sum_{x_i \in N_k(x)} y_i$):** Low bias, high variance!
- **Curse of Dimensionality:** In $p$ dimensions, to capture $10\%$ of the volume of a unit hypercube $[0, 1]^p$, a sub-cube needs edge length $e_p(0.1) = (0.1)^{1/p}$. For $p = 10$, $e_{10}(0.1) = 0.794$ — "nearest" neighbors are actually far away!

### Expected Prediction Error (EPE) Decomposition
At test point $x_0$ with $Y = f(x_0) + \epsilon$ ($\operatorname{Var}(\epsilon) = \sigma_\epsilon^2$):

$$
\operatorname{EPE}(x_0) = \underbrace{\sigma_\epsilon^2}_{\text{Irreducible Noise}} + \underbrace{\big[\mathbb{E}[\hat{f}(x_0)] - f(x_0)\big]^2}_{\text{Bias}^2} + \underbrace{\mathbb{E}\big[(\hat{f}(x_0) - \mathbb{E}[\hat{f}(x_0)])^2\big]}_{\text{Variance}}
$$

---

## 2. Linear Regression, SVD Shrinkage, Ridge & Lasso (Ch. 3)

1. **OLS:** $\hat{\beta}_{\text{OLS}} = (X^\top X)^{-1} X^\top y$. Fails or explodes in variance when features are correlated ($X^\top X$ nearly singular).
2. **Ridge Regression ($\ell_2$ penalty):**

$$
\hat{\beta}_{\text{ridge}} = (X^\top X + \lambda I)^{-1} X^\top y
$$

   - **SVD View:** If $X = U D V^\top$, Ridge shrinks the $j$-th principal component by $\frac{d_j^2}{d_j^2 + \lambda}$ (shrinks low-variance directions *hardest*!).
   - **Effective Degrees of Freedom:** $\operatorname{df}(\lambda) = \operatorname{tr}\big(X(X^\top X + \lambda I)^{-1} X^\top\big) = \sum_{j=1}^p \frac{d_j^2}{d_j^2 + \lambda}$.
3. **Lasso ($\ell_1$ penalty):** $\min_\beta \frac{1}{2}\|y - X\beta\|_2^2 + \lambda \|\beta\|_1$. Sets small coefficients **exactly to zero** (automatic feature selection!).
4. **LARS (Least Angle Regression):** Computes the entire piecewise-linear Lasso solution path as $\lambda$ varies in $O(p^3)$ — the same cost as a single OLS fit!

---

## 3. Step-by-Step "Trivial" Details Explained

- **Why do we always center $X$ and NOT penalize the intercept $\beta_0$ in Ridge/Lasso?**
  If you penalized $\beta_0$, adding $+100$ to all $y_i$ (e.g. changing Celsius to Kelvin) would shrink the intercept toward $0$ and ruin predictions! Centering $X$ ($x_{ij} - \bar{x}_j$) decouples $\hat{\beta}_0 = \bar{y}$ from the slopes $\hat{\beta}_1, \dots, \hat{\beta}_p$.
- **Why does Ridge shrink low-variance directions $d_j$ the most?**
  Because $\frac{d_j^2}{d_j^2 + \lambda} \approx 1$ when $d_j^2 \gg \lambda$, and $\approx 0$ when $d_j^2 \ll \lambda$! Low-$d_j$ directions have huge OLS variance $\propto 1/d_j^2$, so Ridge suppresses them first.
