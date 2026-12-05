# Chapters 15–18: Random Forests, Graphical Models & High-Dimensional ($p \gg N$) Learning

| Field | Details |
| :--- | :--- |
| **Module** | [ESL Module Index](../README.md) |
| **Book Chapters** | Hastie, Tibshirani, Friedman, *ESL* (2nd Ed.), Ch. 15–18 |
| **Prerequisites** | [Ch 7–8: Model Selection & EM](../Ch07-08-Model-Selection-Bootstrap-and-EM/01-Chapter-Notes.md), [Ch 9–10: Trees & Boosting](../Ch09-10-Additive-Models-Trees-and-Boosting/01-Chapter-Notes.md) |
| **Companion Lab** | [ch15_18_rf_highdim.py](ch15_18_rf_highdim.py) |
| **Solved Numericals** | [02-Solved-Numericals.md](02-Solved-Numericals.md) |
| **Key Concepts** | Random Forests, Feature Subsampling ($m \approx \sqrt{p}$), Out-of-Bag (OOB) Error, Graphical Lasso, Precision Matrix $\mathbf{\Theta} = \mathbf{\Sigma}^{-1}$, $p \gg N$, Nearest Shrunken Centroids, Benjamini–Hochberg FDR |

---

## 1. Chapter Overview & Visual Architecture

Chapters 15–18 bring ESL into modern large-scale and high-dimensional statistics. Chapter 15 upgrades Bagging into **Random Forests** by decorrelating trees via random feature subsampling. Chapter 17 introduces **Undirected Graphical Models** (discovering conditional independence from sparse precision matrices $\mathbf{\Theta} = \mathbf{\Sigma}^{-1}$). Chapter 18 tackles the **$p \gg N$ regime** (e.g., genomics with $p = 10{,}000$ features and $N = 100$ samples), where classical covariance matrices are singular and multiple testing requires **False Discovery Rate (FDR)** control.

```mermaid
flowchart LR
    RF["Ch 15: Random Forests (m ~ sqrt(p) Features per Split, OOB Error)"] --> VarDrop["Slashes Tree Correlation rho"]
    GM["Ch 17: Gaussian Graphical Model (Graphical Lasso)"] --> Prec["Sparse Precision Theta = Sigma^-1 (Theta_ij = 0 -> Cond. Indep.)"]
    HD["Ch 18: High-Dim p >> N (Singular Sigma_hat)"] --> NSC["Nearest Shrunken Centroids / Min-Norm Ridge"]
    HD --> FDR["Benjamini-Hochberg FDR Control"]
```

---

## 2. Beginner Intuition ("Why This Exists")

- **Why Bagging wasn't enough (Random Forests):** If one strong predictor dominates a dataset, *every* bootstrap tree in Bagging picks it at the root split, making all trees look alike (high correlation $\rho$) and stalling variance reduction at $\rho \sigma^2$. Forcing each split to choose from only $m \approx \sqrt{p}$ random features gives weaker predictors a chance, breaking tree correlation $\rho$!
- **Covariance $\mathbf{\Sigma}$ vs. Precision $\mathbf{\Theta} = \mathbf{\Sigma}^{-1}$:** If $A \to B \to C$ is a chain, $A$ and $C$ are *marginally* correlated ($\Sigma_{AC} > 0$) even though $A$ and $C$ are **conditionally independent** given $B$. The precision matrix $\mathbf{\Theta} = \mathbf{\Sigma}^{-1}$ strips away indirect paths so $\Theta_{AC} = 0$!
- **Why $p \gg N$ breaks classical ML:** With $N = 100$ patients and $p = 10{,}000$ genes, $\hat{\mathbf{\Sigma}} \in \mathbb{R}^{p \times p}$ has rank at most $N - 1 = 99$, so $\hat{\mathbf{\Sigma}}^{-1}$ does not exist—requiring diagonal/shrunken regularization and multiplicity-adjusted hypothesis testing.

---

## 3. Core Mathematics & Derivations

Let $\mathbf{X} \in \mathbb{R}^{N \times p}$ be the data matrix, $\mathbf{S} = \frac{1}{N}\mathbf{X}^\top \mathbf{X} \in \mathbb{R}^{p \times p}$ the sample covariance, and $\mathbf{\Theta} = \mathbf{\Sigma}^{-1} \in \mathbb{R}^{p \times p}$ the precision matrix.

### 3.1 Random Forests (Chapter 15)

- **Key Upgrade over Bagging:** At each tree split, consider only a random subset of $m \approx \sqrt{p}$ (classification) or $m \approx p/3$ (regression) features.
- **Variance Reduction:** Slashes pairwise tree correlation $\rho$, driving ensemble variance $\rho \sigma^2 + \frac{1-\rho}{B}\sigma^2$ down without adding appreciable bias.
- **Out-of-Bag (OOB) Error:** Each bootstrap sample leaves out $\approx e^{-1} \approx 36.8\%$ of training rows. Predicting each row $i$ using only trees where $i$ was OOB yields a free CV-like validation error.

### 3.2 Undirected Graphical Models (Chapter 17) & High-Dim $p \gg N$ (Chapter 18)

- **Gaussian Graphical Model (Graphical Lasso):** Maximize the $\ell_1$-penalized Gaussian log-likelihood over positive-definite precision matrices $\mathbf{\Theta} \succ \mathbf{0}$:

$$
\max_{\mathbf{\Theta} \succ \mathbf{0}} \; \log\det \mathbf{\Theta} - \operatorname{tr}(\mathbf{S} \mathbf{\Theta}) - \lambda \Vert \mathbf{\Theta} \Vert_1
$$

  Zero off-diagonal entry $\Theta_{ij} = 0$ means variables $i$ and $j$ are **conditionally independent** given all other variables ($X_i \perp X_j \mid X_{-\{i,j\}}$).
- **$p \gg N$ High-Dimensional Learning (Ch. 18):** When $p \gg N$, OLS/QDA fail because $\hat{\mathbf{\Sigma}}$ is singular. Key remedies:
  - **Nearest Shrunken Centroids (PAM):** Shrink class centroids toward the overall centroid via soft-thresholding $\operatorname{sign}(d_{kj})(|d_{kj}| - \Delta)_+$.
  - **Min-Norm Ridge ($\lambda \to 0^+$):** Converges to the minimum-$\ell_2$-norm interpolator $\mathbf{X}^\top(\mathbf{X}\mathbf{X}^\top)^{-1}\mathbf{y}$.
  - **Benjamini–Hochberg FDR Control:** Order $p$-values $p_{(1)} \le \dots \le p_{(p)}$ and reject up to the largest $k$ with $p_{(k)} \le \frac{k}{p} q$ to bound expected False Discovery Rate $\le q$.

### 3.3 Step-by-Step "Trivial" Details Explained

- **Why is $\approx 36.8\%$ of data Out-of-Bag (OOB) in each bootstrap sample?**
  Drawing $N$ times uniformly with replacement gives each row $(1 - \frac{1}{N})$ probability of *not* being picked on a single draw. Across $N$ independent draws:

$$
P(\text{row } i \text{ never picked}) = \left(1 - \frac{1}{N}\right)^N \xrightarrow{N \to \infty} e^{-1} \approx 0.3679
$$

---

## 4. Algorithms, Failure Modes & Edge Cases

### Graphical Lasso & $p \gg N$ Workflow
1. Standardize $\mathbf{X} \in \mathbb{R}^{N \times p}$ and compute sample covariance $\mathbf{S} \in \mathbb{R}^{p \times p}$.
2. Solve Graphical Lasso (block coordinate descent on columns/rows of $\mathbf{W} = \mathbf{\Theta}^{-1}$) for a grid of $\lambda$, selecting $\lambda$ by BIC or CV.
3. For $p \gg N$ screening, control FDR with Benjamini–Hochberg rather than raw $p < 0.05$ thresholds.

### Failure Modes & Edge Cases
- **RF with $m = p$:** Setting `max_features = p` turns Random Forest back into plain Bagging—losing the decorrelation benefit.
- **RF extrapolation failure:** Because trees average leaf training targets, Random Forests **cannot extrapolate** predictions outside the range of training $y_i$ values (unlike linear models).
- **Non-positive-definite $\mathbf{S}$ in Graphical Lasso:** When $p > N$, $\mathbf{S}$ is singular; $\lambda > 0$ on the off-diagonal (or diagonal) ensures $\mathbf{\Theta} \succ \mathbf{0}$ remains strictly positive definite.

---

## 5. Lab & Companion Walkthrough

- **Python Lab ([ch15_18_rf_highdim.py](ch15_18_rf_highdim.py)):** Verifies the asymptotic OOB fraction $e^{-1} \approx 0.3679$ via simulation and constructs a 3-node Markov chain covariance $\mathbf{\Sigma}$ where $\Sigma_{13} > 0$ while precision $\Theta_{13} = 0$ (conditional independence).
- **Solved Numericals ([02-Solved-Numericals.md](02-Solved-Numericals.md)):**
  - *Type 1:* Computing Nearest Shrunken Centroids via soft-thresholding in a $p \gg N$ example.
  - *Type 2:* Inverting $\mathbf{\Sigma}$ to $\mathbf{\Theta} = \mathbf{\Sigma}^{-1}$ to read off conditional independence $\Theta_{13} = 0$.

---

## 6. Summary & Key Takeaways

- **Random Forests** subsample $m \approx \sqrt{p}$ (or $p/3$) features per split to slash tree correlation $\rho$, and use the $\approx 36.8\%$ OOB samples for free validation.
- **Graphical Lasso** estimates a sparse precision matrix $\mathbf{\Theta} = \mathbf{\Sigma}^{-1}$ where $\Theta_{ij} = 0 \iff X_i \perp X_j \mid X_{-\{i,j\}}$.
- **$p \gg N$ Learning** replaces singular $\hat{\mathbf{\Sigma}}^{-1}$ with shrunken centroids / $\ell_2$ regularization and controls false positives via Benjamini–Hochberg FDR.

---

← [Previous: Ch 13–14 — Unsupervised Learning](../Ch13-14-Unsupervised-PCA-ICA-Clustering/01-Chapter-Notes.md) | [Module Index](../README.md) | *End of Module* →
