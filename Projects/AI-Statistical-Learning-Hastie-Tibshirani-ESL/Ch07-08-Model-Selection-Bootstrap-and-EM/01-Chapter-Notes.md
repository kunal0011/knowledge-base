# Chapters 7–8: Model Selection, Bootstrap, Bagging & EM

> **Reference:** Hastie, Tibshirani, Friedman, *ESL*, Ch. 7–8  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch07_08_selection_em.py](ch07_08_selection_em.py)

---

## 1. Optimism of Training Error & Model Selection (Chapter 7)

Training error $\overline{\text{err}}$ is **optimistically biased** because the model was fit to the same data!
For any linear smoother $\hat{\mathbf{y}} = S \mathbf{y}$:

$$
\text{Optimism} = \frac{2}{N} \sum_{i=1}^N \operatorname{Cov}(\hat{y}_i, y_i) = \frac{2 \operatorname{tr}(S)}{N} \sigma_\epsilon^2
$$

This gives **$C_p = \overline{\text{err}} + \frac{2 d}{N} \hat{\sigma}_\epsilon^2$**, **AIC** ($-2\ell + 2d$), **BIC** ($-2\ell + d \ln N$), and **$K$-fold Cross-Validation** (watch out for **data leakage**: always do feature selection / scaling *inside* each CV fold!).

---

## 2. Bootstrap, Bagging & The EM Algorithm (Chapter 8)

- **Bagging (Bootstrap Aggregating):** Average predictions over $B$ bootstrap trees $\hat{f}_{\text{bag}}(x) = \frac{1}{B} \sum_{b=1}^B \hat{f}^{*b}(x)$. If $B$ trees have variance $\sigma^2$ and pairwise correlation $\rho$, the ensemble variance drops to:

$$
\rho \sigma^2 + \frac{1 - \rho}{B} \sigma^2
$$

  *(Reduces variance dramatically without increasing bias!)*
- **EM Algorithm (Gaussian Mixtures):** Alternate E-step (compute soft responsibilities $\hat{\gamma}_i$) and M-step (weighted MLE updates of $\mu_k, \sigma_k^2, \pi_k$).

---

## 3. Step-by-Step "Trivial" Details Explained

- **Why does Bagging's variance stop at $\rho \sigma^2$ as $B \to \infty$?**
  For $B$ identically distributed RVs $Z_1, \dots, Z_B$ with variance $\sigma^2$ and correlation $\rho$:

$$
\operatorname{Var}\!\left(\frac{1}{B}\sum_{b=1}^B Z_b\right) = \frac{1}{B^2}\left(B\sigma^2 + B(B-1)\rho\sigma^2\right) = \frac{\sigma^2}{B} + \left(1 - \frac{1}{B}\right)\rho\sigma^2 = \rho\sigma^2 + \frac{1 - \rho}{B}\sigma^2
$$

  As $B \to \infty$, $\frac{1-\rho}{B}\sigma^2 \to 0$, leaving $\rho\sigma^2$ — which is why **Random Forests** (Ch. 15) subsample features to **reduce $\rho$**!
