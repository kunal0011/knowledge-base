# Chapters 1–3: Linear Models, Bias–Variance & Shrinkage (Ridge / Lasso)

| Field | Details |
| :--- | :--- |
| **Module** | [ESL Module Index](../README.md) |
| **Book Chapters** | Hastie, Tibshirani, Friedman, *ESL* (2nd Ed.), Ch. 1–3 |
| **Prerequisites** | [Linear Algebra (Strang)](../../AI-Linear-Algebra-Gilbert-Strang/README.md), [All of Statistics (Wasserman)](../../AI-Statistics-Wasserman-All-of-Statistics/README.md) |
| **Companion Lab** | [ch01_03_shrinkage.py](ch01_03_shrinkage.py) |
| **Solved Numericals** | [02-Solved-Numericals.md](02-Solved-Numericals.md) |
| **Key Concepts** | OLS, $k$-NN, Curse of Dimensionality, Bias–Variance Tradeoff, Ridge ($\ell_2$), Lasso ($\ell_1$), SVD Shrinkage, LARS |

---

## 1. Chapter Overview & Visual Architecture

Chapters 1–3 introduce the core tension of supervised learning: balancing model **bias** and **variance** under finite data. They contrast global parametric **Ordinary Least Squares (OLS)** with local nonparametric **$k$-Nearest Neighbors ($k$-NN)**, explain why local neighborhoods collapse in high dimensions, and resolve OLS instability under collinearity via **Ridge** ($\ell_2$) and **Lasso** ($\ell_1$) shrinkage.

```mermaid
flowchart LR
    X["Design Matrix X (N x p) and Target y (N x 1)"] --> OLS["OLS (Low Bias, High Variance if Collinear)"]
    X --> KNN["k-NN (Low Bias, Fails in High p)"]
    OLS --> SVD["SVD of Centered X (U D V^T)"]
    SVD --> Ridge["Ridge L2 Penalty (Shrinks Small d_j Hardest)"]
    OLS --> Lasso["Lasso L1 Penalty (Exact Zeroes via Soft Thresholding)"]
    Lasso --> LARS["LARS (Full Path in O(p^3))"]
```

---

## 2. Beginner Intuition ("Why This Exists")

Imagine predicting house prices from 20 correlated features (square footage, number of rooms, lot size, etc.):
- **Why pure OLS breaks:** When two features are nearly collinear, $\mathbf{X}^\top \mathbf{X}$ has tiny eigenvalues $d_j^2 \approx 0$. Inverting $(\mathbf{X}^\top \mathbf{X})^{-1}$ amplifies noise by $1/d_j^2$, giving huge, wildly oscillating weights ($\hat{\beta}_1 = +10{,}000$, $\hat{\beta}_2 = -9{,}998$) that overfit training noise.
- **Why $k$-NN breaks in high dimensions:** In $p$ dimensions, capturing just $10\%$ of the volume of a unit hypercube $[0, 1]^p$ requires an edge length $e_p(0.1) = (0.1)^{1/p}$. For $p = 10$, $e_{10}(0.1) = 0.794$—you must span nearly $80\%$ of every feature's range, so "nearest" neighbors are no longer local!
- **Core mental model:** Shrinkage methods (**Ridge** and **Lasso**) trade a small, controlled increase in bias for a massive drop in variance by penalizing coefficient magnitude.

---

## 3. Core Mathematics & Derivations

Let $\mathbf{X} \in \mathbb{R}^{N \times p}$ be the centered design matrix, $\mathbf{y} \in \mathbb{R}^N$ the response vector, and $\mathbf{\beta} \in \mathbb{R}^p$ the coefficient vector.

### 3.1 Two Paradigms & Expected Prediction Error (EPE)

- **Linear Model ($\hat{Y} = \mathbf{x}^\top \hat{\mathbf{\beta}}$):** Low variance, high structural bias (assumes global linearity).
- **$k$-Nearest Neighbors ($\hat{Y}(x) = \frac{1}{k}\sum_{x_i \in N_k(x)} y_i$):** Low bias, high variance!

At test point $x_0$ with $Y = f(x_0) + \epsilon$ ($\operatorname{Var}(\epsilon) = \sigma_\epsilon^2$), the Expected Prediction Error decomposes as:

$$
\operatorname{EPE}(x_0) = \underbrace{\sigma_\epsilon^2}_{\text{Irreducible Noise}} + \underbrace{\big[\mathbb{E}[\hat{f}(x_0)] - f(x_0)\big]^2}_{\text{Bias}^2} + \underbrace{\mathbb{E}\big[(\hat{f}(x_0) - \mathbb{E}[\hat{f}(x_0)])^2\big]}_{\text{Variance}}
$$

### 3.2 OLS, Ridge ($\ell_2$), SVD Shrinkage & Effective Degrees of Freedom

1. **OLS:** Minimizing $\Vert \mathbf{y} - \mathbf{X}\mathbf{\beta} \Vert_2^2$ yields:

$$
\hat{\mathbf{\beta}}_{\text{OLS}} = (\mathbf{X}^\top \mathbf{X})^{-1} \mathbf{X}^\top \mathbf{y}
$$

2. **Ridge Regression ($\ell_2$ penalty):** Minimizing $\Vert \mathbf{y} - \mathbf{X}\mathbf{\beta} \Vert_2^2 + \lambda \Vert \mathbf{\beta} \Vert_2^2$ ($\lambda \ge 0$) yields:

$$
\hat{\mathbf{\beta}}_{\text{ridge}} = (\mathbf{X}^\top \mathbf{X} + \lambda \mathbf{I}_p)^{-1} \mathbf{X}^\top \mathbf{y}
$$

- **SVD View:** Let $\mathbf{X} = \mathbf{U} \mathbf{D} \mathbf{V}^\top$ with $\mathbf{U} \in \mathbb{R}^{N \times p}$, $\mathbf{D} = \operatorname{diag}(d_1, \dots, d_p) \in \mathbb{R}^{p \times p}$, and $\mathbf{V} \in \mathbb{R}^{p \times p}$. The fitted vector $\hat{\mathbf{y}}_{\text{ridge}} = \mathbf{X}\hat{\mathbf{\beta}}_{\text{ridge}} \in \mathbb{R}^N$ is:

$$
\hat{\mathbf{y}}_{\text{ridge}} = \sum_{j=1}^p \mathbf{u}_j \frac{d_j^2}{d_j^2 + \lambda} \mathbf{u}_j^\top \mathbf{y}
$$

Ridge shrinks the $j$-th principal component by $\frac{d_j^2}{d_j^2 + \lambda}$ (shrinking low-variance directions *hardest*).

- **Effective Degrees of Freedom:**

$$
\operatorname{df}(\lambda) = \operatorname{tr}\big(\mathbf{X}(\mathbf{X}^\top \mathbf{X} + \lambda \mathbf{I}_p)^{-1} \mathbf{X}^\top\big) = \sum_{j=1}^p \frac{d_j^2}{d_j^2 + \lambda}
$$

### 3.3 Lasso ($\ell_1$) & LARS

3. **Lasso ($\ell_1$ penalty):**

$$
\hat{\mathbf{\beta}}_{\text{lasso}} = \arg\min_{\mathbf{\beta} \in \mathbb{R}^p} \left( \frac{1}{2}\Vert \mathbf{y} - \mathbf{X}\mathbf{\beta} \Vert_2^2 + \lambda \Vert \mathbf{\beta} \Vert_1 \right)
$$

Unlike Ridge, the $\ell_1$ diamond constraint has corners on the coordinate axes, setting small coefficients **exactly to zero** (automatic feature selection). For an orthonormal design ($\mathbf{X}^\top \mathbf{X} = \mathbf{I}_p$), the Lasso solution reduces coordinate-wise to soft-thresholding:

$$
\hat{\beta}_j^{\text{lasso}} = \operatorname{sign}(\hat{\beta}_j^{\text{OLS}})\big(|\hat{\beta}_j^{\text{OLS}}| - \lambda\big)_+
$$

4. **LARS (Least Angle Regression):** Computes the entire piecewise-linear Lasso solution path as $\lambda$ varies in $O(p^3)$—the same asymptotic cost as a single OLS fit.

### 3.4 Step-by-Step "Trivial" Details Explained

- **Why do we always center $\mathbf{X}$ and NOT penalize the intercept $\beta_0$ in Ridge/Lasso?**
  If you penalized $\beta_0$, adding $+100$ to all $y_i$ (e.g., changing Celsius to Kelvin) would shrink the intercept toward $0$ and ruin predictions. Centering $\mathbf{X}$ ($x_{ij} - \bar{x}_j$) decouples $\hat{\beta}_0 = \bar{y}$ from the slopes $\hat{\beta}_1, \dots, \hat{\beta}_p$.
- **Why does Ridge shrink low-variance directions $d_j$ the most?**
  Because $\frac{d_j^2}{d_j^2 + \lambda} \approx 1$ when $d_j^2 \gg \lambda$, and $\approx 0$ when $d_j^2 \ll \lambda$. Low-$d_j$ directions have huge OLS variance $\propto 1/d_j^2$, so Ridge suppresses them first.

---

## 4. Algorithms, Failure Modes & Edge Cases

### Ridge & Lasso Workflow
1. Center each column of $\mathbf{X}$ to mean $0$ and standardize to unit variance ($\frac{1}{N}\sum_i x_{ij}^2 = 1$) so the penalty treats all features fairly.
2. Set $\hat{\beta}_0 = \bar{y}$ and work with centered $\tilde{\mathbf{y}} = \mathbf{y} - \bar{y}$.
3. Select $\lambda$ via $K$-fold cross-validation (see Ch. 7), not on training error.

### Failure Modes & Edge Cases
- **Unscaled features:** Ridge/Lasso are **not** scale-invariant. Measuring a feature in millimeters instead of meters multiplies its coefficient by $10^3$, distorting the penalty unless features are standardized.
- **Lasso with $p > N$:** Lasso can select at most $N$ non-zero variables before saturating, and when features are strongly correlated, it arbitrarily picks one and zeroes the others (Elastic Net mixes $\ell_1 + \ell_2$ to group them).
- **Rank-deficient OLS ($p > N$ or exact collinearity):** $(\mathbf{X}^\top \mathbf{X})^{-1}$ does not exist; Ridge with any $\lambda > 0$ makes $\mathbf{X}^\top \mathbf{X} + \lambda \mathbf{I}_p$ strictly positive definite and invertible.

---

## 5. Lab & Companion Walkthrough

- **Python Lab ([ch01_03_shrinkage.py](ch01_03_shrinkage.py)):** Computes Ridge effective degrees of freedom $\operatorname{df}(\lambda) = \sum_j \frac{d_j^2}{d_j^2 + \lambda}$ via SVD on a concrete $2 \times 2$ singular-value example and verifies the closed-form value $\frac{16}{19} + \frac{1}{4}$.
- **Solved Numericals ([02-Solved-Numericals.md](02-Solved-Numericals.md)):**
  - *Type 1:* Computing Ridge shrinkage factors and $\operatorname{df}(\lambda)$ by hand from singular values $d_1, d_2$.
  - *Type 2:* Comparing OLS, Ridge proportional shrinkage, and Lasso soft-thresholding on an orthonormal design.

---

## 6. Summary & Key Takeaways

- **Bias–Variance Tradeoff:** $\operatorname{EPE}(x_0) = \sigma_\epsilon^2 + \text{Bias}^2 + \text{Variance}$; $k$-NN has low bias/high variance and suffers from the curse of dimensionality as $p$ grows.
- **Ridge ($\ell_2$):** Shrinks coefficients continuously via $\frac{d_j^2}{d_j^2 + \lambda}$, stabilizing collinear $(\mathbf{X}^\top \mathbf{X})^{-1}$ without zeroing features.
- **Lasso ($\ell_1$):** Produces sparse models by setting small coefficients exactly to zero; LARS traces the entire path in $O(p^3)$.
- **Always center and standardize $\mathbf{X}$**, and never penalize the intercept $\beta_0 = \bar{y}$.

---

← *Start of Module* | [Module Index](../README.md) | [Next: Ch 4 — Linear Classification →](../Ch04-Linear-Classification-LDA-Logistic/01-Chapter-Notes.md)
