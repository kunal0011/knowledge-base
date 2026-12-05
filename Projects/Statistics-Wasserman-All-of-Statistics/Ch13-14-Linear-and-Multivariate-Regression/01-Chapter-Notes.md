# Chapters 13–14: Linear Regression & Multivariate Models

> **Reference:** Wasserman, *All of Statistics*, Ch. 13–14  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch13_14_regression.py](ch13_14_regression.py)

---

## 1. Linear Regression & Gauss–Markov (Chapter 13)

Model: $Y = X \beta + \epsilon$, where $X \in \mathbb{R}^{n \times p}$, $\mathbb{E}[\epsilon] = 0$, $\operatorname{Cov}(\epsilon) = \sigma^2 I_n$.
- **OLS Estimator:** $\hat{\beta} = (X^\top X)^{-1} X^\top Y$, with $\operatorname{Cov}(\hat{\beta}) = \sigma^2 (X^\top X)^{-1}$ and unbiased variance $\hat{\sigma}^2 = \frac{1}{n - p} \|Y - X\hat{\beta}\|_2^2$.
- **Gauss–Markov Theorem:** Among all linear unbiased estimators, $\hat{\beta}_{\text{OLS}}$ has the **minimum variance**!
- **Model Selection (Why Training Error Lies):** Adding useless features always lowers training RSS! Penalize model size $p$:
  - **Mallows $C_p$ / AIC:** $\hat{R}_{\text{train}} + 2 \frac{p}{n} \hat{\sigma}^2$ (or $-2\ell(\hat{\beta}) + 2p$).
  - **BIC:** $-2\ell(\hat{\beta}) + p \ln n$ (heavier penalty $\ln n > 2$; consistent for picking true model!).
  - **Cross-Validation (LOOCV Shortcut for Linear Models):** $\text{LOOCV} = \frac{1}{n} \sum_{i=1}^n \left(\frac{Y_i - \hat{Y}_i}{1 - H_{ii}}\right)^2$, where $H = X(X^\top X)^{-1} X^\top$ is the **Hat Matrix**!

---

## 2. Multivariate Models (Chapter 14)

- **Multivariate Normal $X \sim \mathcal{N}_d(\mu, \Sigma)$:**
  - MLE: $\hat{\mu} = \bar{X}$, $\hat{\Sigma} = \frac{1}{n} \sum_{i=1}^n (X_i - \bar{X})(X_i - \bar{X})^\top$.
  - **Zero Precision = Conditional Independence:** If $(\Sigma^{-1})_{ij} = 0$, then $X_i \perp X_j \mid X_{-\{i,j\}}$! (Basis of Gaussian Graphical Models.)

---

## 3. Step-by-Step "Trivial" Details Explained

- **Why is $\operatorname{Cov}(\hat{\beta}) = \sigma^2 (X^\top X)^{-1}$?**
  Write $\hat{\beta} = M Y$ where $M = (X^\top X)^{-1} X^\top$ is a fixed matrix. Using $\operatorname{Cov}(MY) = M \operatorname{Cov}(Y) M^\top$ and $\operatorname{Cov}(Y) = \sigma^2 I_n$:

$$
\operatorname{Cov}(\hat{\beta}) = \sigma^2 (X^\top X)^{-1} X^\top X (X^\top X)^{-1} = \sigma^2 (X^\top X)^{-1}
$$

- **Why does the Hat Matrix diagonal $H_{ii}$ sit in $(0, 1)$ and appear in LOOCV?**
  $H = X(X^\top X)^{-1}X^\top$ is an **orthogonal projection matrix** ($H^2 = H, H^\top = H$). Thus $H_{ii} = (H^2)_{ii} = \sum_j H_{ij}^2 = H_{ii}^2 + \sum_{j \neq i} H_{ij}^2 \ge H_{ii}^2 \implies 0 \le H_{ii} \le 1$. High $H_{ii}$ means point $i$ pulls the fitted line strongly toward itself (**high leverage**), so removing point $i$ inflates its residual by $\frac{1}{1 - H_{ii}}$.
