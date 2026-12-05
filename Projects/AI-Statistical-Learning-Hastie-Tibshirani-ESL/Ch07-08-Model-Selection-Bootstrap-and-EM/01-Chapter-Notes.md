# Chapters 7–8: Model Selection, Bootstrap, Bagging & EM

| Field | Details |
| :--- | :--- |
| **Module** | [ESL Module Index](../README.md) |
| **Book Chapters** | Hastie, Tibshirani, Friedman, *ESL* (2nd Ed.), Ch. 7–8 |
| **Prerequisites** | [Ch 5–6: Splines & Kernel Smoothing](../Ch05-06-Basis-Splines-and-Kernel-Smoothing/01-Chapter-Notes.md), [All of Statistics (Wasserman)](../../AI-Statistics-Wasserman-All-of-Statistics/README.md) |
| **Companion Lab** | [ch07_08_selection_em.py](ch07_08_selection_em.py) |
| **Solved Numericals** | [02-Solved-Numericals.md](02-Solved-Numericals.md) |
| **Key Concepts** | Training Optimism, Effective Parameters $\operatorname{tr}(\mathbf{S})$, $C_p$, AIC, BIC, $K$-Fold CV, Data Leakage, Bootstrap, Bagging, EM Algorithm |

---

## 1. Chapter Overview & Visual Architecture

Chapters 7–8 answer two foundational questions: **how do we estimate true test error** when we only have training data (Ch. 7), and **how do we use resampling and latent-variable inference** to quantify uncertainty, reduce variance via Bagging, and fit mixture models via EM (Ch. 8).

```mermaid
flowchart LR
    Train["Training Error err_bar (Optimistically Biased)"] --> Opt["Add Optimism Penalty: 2*d*sigma^2 / N"]
    Opt --> IC["In-Sample Criteria: Cp, AIC, BIC"]
    Train --> CV["Out-of-Sample: K-Fold CV (Preprocessing Inside Folds)"]
    Data["Training Set Z"] --> Boot["Bootstrap Resamples Z*1 ... Z*B"]
    Boot --> Bag["Bagging: Average B Trees (Var = rho*sigma^2 + (1-rho)*sigma^2/B)"]
    Latent["Latent Mixture Z"] --> EM["EM Algorithm: Alternate E-Step and M-Step"]
```

---

## 2. Beginner Intuition ("Why This Exists")

- **Why training error lies:** A flexible model chases random noise in the training set, so $\overline{\text{err}}$ always looks better than real-world test error. The gap between in-sample error and training error is called **optimism**—and it grows linearly with the model's effective degrees of freedom $d$.
- **Why Bagging works:** Deep decision trees have low bias but massive variance (small changes in training data flip splits). Averaging $B$ trees trained on bootstrap samples cancels out idiosyncratic noise, *unless* all trees make the same splits (high correlation $\rho$).
- **Why EM works:** In a Gaussian Mixture Model (GMM), if we knew which cluster generated each point, MLE would be trivial; if we knew the cluster parameters, assigning points would be trivial. EM breaks the chicken-and-egg loop by alternating soft assignments (E-step) and weighted parameter updates (M-step).

---

## 3. Core Mathematics & Derivations

Let $\mathbf{y} \in \mathbb{R}^N$ be the response vector, $\hat{\mathbf{y}} = \mathbf{S}\mathbf{y} \in \mathbb{R}^N$ the predictions of a linear smoother with smoother matrix $\mathbf{S} \in \mathbb{R}^{N \times N}$, and $\sigma_\epsilon^2$ the noise variance.

### 3.1 Optimism of Training Error & Model Selection (Chapter 7)

Training error $\overline{\text{err}} = \frac{1}{N}\sum_{i=1}^N L(y_i, \hat{f}(x_i))$ is **optimistically biased**. For squared-error loss and any linear smoother $\hat{\mathbf{y}} = \mathbf{S}\mathbf{y}$:

$$
\text{Optimism} = \frac{2}{N} \sum_{i=1}^N \operatorname{Cov}(\hat{y}_i, y_i) = \frac{2 \operatorname{tr}(\mathbf{S})}{N} \sigma_\epsilon^2
$$

With $d = \operatorname{tr}(\mathbf{S})$ effective parameters, this yields the core selection criteria:

- **Mallows $C_p$:** $C_p = \overline{\text{err}} + \frac{2 d}{N} \hat{\sigma}_\epsilon^2$
- **AIC:** $\text{AIC} = -2\ell + 2d$ (minimizing prediction error; tends to pick slightly larger models)
- **BIC:** $\text{BIC} = -2\ell + d \ln N$ (consistent for selecting the true model as $N \to \infty$, penalizing complexity harder when $\ln N > 2$)
- **$K$-Fold Cross-Validation:** Directly estimates extra-sample error by holding out $1/K$ of the data per fold.

### 3.2 Bootstrap, Bagging & The EM Algorithm (Chapter 8)

- **Bagging (Bootstrap Aggregating):** Average predictions over $B$ bootstrap trees $\hat{f}_{\text{bag}}(\mathbf{x}) = \frac{1}{B} \sum_{b=1}^B \hat{f}^{*b}(\mathbf{x})$. If $B$ trees each have variance $\sigma^2$ and pairwise correlation $\rho$, the ensemble variance is:

$$
\operatorname{Var}\!\big(\hat{f}_{\text{bag}}(\mathbf{x})\big) = \rho \sigma^2 + \frac{1 - \rho}{B} \sigma^2
$$

  *(Reduces variance dramatically without increasing bias.)*

- **EM Algorithm (Gaussian Mixtures):** For $K$ components with parameters $\theta = \{\pi_k, \mathbf{\mu}_k, \mathbf{\Sigma}_k\}_{k=1}^K$:
  1. **E-step:** Compute soft responsibilities $\hat{\gamma}_{ik} \in [0, 1]$ ($\mathbf{\Gamma} \in \mathbb{R}^{N \times K}$):

$$
\hat{\gamma}_{ik} = \frac{\hat{\pi}_k \, \mathcal{N}(\mathbf{x}_i \mid \hat{\mathbf{\mu}}_k, \hat{\mathbf{\Sigma}}_k)}{\sum_{l=1}^K \hat{\pi}_l \, \mathcal{N}(\mathbf{x}_i \mid \hat{\mathbf{\mu}}_l, \hat{\mathbf{\Sigma}}_l)}
$$

  2. **M-step:** Update $\hat{\pi}_k = \frac{N_k}{N}$, $\hat{\mathbf{\mu}}_k = \frac{1}{N_k}\sum_{i=1}^N \hat{\gamma}_{ik} \mathbf{x}_i$, and $\hat{\mathbf{\Sigma}}_k = \frac{1}{N_k}\sum_{i=1}^N \hat{\gamma}_{ik}(\mathbf{x}_i - \hat{\mathbf{\mu}}_k)(\mathbf{x}_i - \hat{\mathbf{\mu}}_k)^\top$ where $N_k = \sum_{i=1}^N \hat{\gamma}_{ik}$.

### 3.3 Step-by-Step "Trivial" Details Explained

- **Why does Bagging's variance stop at $\rho \sigma^2$ as $B \to \infty$?**
  For $B$ identically distributed random variables $Z_1, \dots, Z_B$ with variance $\sigma^2$ and correlation $\rho$:

$$
\operatorname{Var}\!\left(\frac{1}{B}\sum_{b=1}^B Z_b\right) = \frac{1}{B^2}\left(B\sigma^2 + B(B-1)\rho\sigma^2\right) = \frac{\sigma^2}{B} + \left(1 - \frac{1}{B}\right)\rho\sigma^2 = \rho\sigma^2 + \frac{1 - \rho}{B}\sigma^2
$$

  As $B \to \infty$, $\frac{1-\rho}{B}\sigma^2 \to 0$, leaving $\rho\sigma^2$—which is why **Random Forests** (Ch. 15) subsample features to **reduce $\rho$**.

---

## 4. Algorithms, Failure Modes & Edge Cases

### Proper $K$-Fold Cross-Validation Protocol
1. Split indices $\{1, \dots, N\}$ into $K$ disjoint folds (stratified for classification).
2. Inside each fold $k$, fit **all** preprocessing (scaling, PCA, feature screening) on the training folds only.
3. Transform the validation fold $k$ and evaluate loss; average across folds.

### Failure Modes & Edge Cases
- **Data leakage in CV:** Selecting top features on the *full* dataset before running $K$-fold CV produces artificially near-zero CV error even on pure random noise. Always nest feature selection inside each CV fold.
- **One-Standard-Error Rule:** CV curves are often flat near the minimum; picking the simplest model within $1$ SE of the minimum CV error avoids overfitting to the CV split.
- **EM singularities in GMMs:** If a Gaussian component collapses onto a single data point $\mathbf{x}_i$, its variance $\hat{\mathbf{\Sigma}}_k \to \mathbf{0}$ and log-likelihood $\to +\infty$. Guard by adding a small diagonal jitter $\epsilon \mathbf{I}_p$ or using MAP priors.
- **EM local optima:** EM is guaranteed to monotonically increase log-likelihood, but converges to a local optimum; run multiple random or $k$-means initializations.

---

## 5. Lab & Companion Walkthrough

- **Python Lab ([ch07_08_selection_em.py](ch07_08_selection_em.py)):** Verifies the Bagging variance reduction formula ($\rho\sigma^2 + \frac{1-\rho}{B}\sigma^2 = 4.6$ for $B=10$) and compares two models via Mallows $C_p$, confirming $C_p(A) < C_p(B)$.
- **Solved Numericals ([02-Solved-Numericals.md](02-Solved-Numericals.md)):**
  - *Type 1:* Computing Bagging ensemble variance for finite $B$ and $B \to \infty$.
  - *Type 2:* Comparing competing models using Mallows $C_p = \overline{\text{err}} + \frac{2d}{N}\hat{\sigma}_\epsilon^2$.

---

## 6. Summary & Key Takeaways

- **Optimism** of training error scales as $\frac{2d}{N}\sigma_\epsilon^2$ for linear smoothers ($d = \operatorname{tr}(\mathbf{S})$), giving $C_p$ and AIC.
- **Cross-Validation** must wrap every data-dependent step (scaling, feature selection) inside each fold to prevent data leakage.
- **Bagging** cuts variance to $\rho\sigma^2 + \frac{1-\rho}{B}\sigma^2$, hitting a floor at $\rho\sigma^2$ due to tree correlation.
- **EM** maximizes marginal likelihood with latent variables via alternating E-steps (responsibilities) and M-steps (weighted MLE).

---

← [Previous: Ch 5–6 — Splines & Kernel Smoothing](../Ch05-06-Basis-Splines-and-Kernel-Smoothing/01-Chapter-Notes.md) | [Module Index](../README.md) | [Next: Ch 9–10 — Trees & Boosting →](../Ch09-10-Additive-Models-Trees-and-Boosting/01-Chapter-Notes.md)
