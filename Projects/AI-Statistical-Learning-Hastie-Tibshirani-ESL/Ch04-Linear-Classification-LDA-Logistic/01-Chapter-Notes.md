# Chapter 4: Linear Classification (LDA, QDA & Logistic Regression)

| Field | Details |
| :--- | :--- |
| **Module** | [ESL Module Index](../README.md) |
| **Book Chapters** | Hastie, Tibshirani, Friedman, *ESL* (2nd Ed.), Ch. 4 |
| **Prerequisites** | [Ch 1–3: Linear Models & Shrinkage](../Ch01-03-Linear-Models-and-Shrinkage/01-Chapter-Notes.md) |
| **Companion Lab** | [ch04_classification.py](ch04_classification.py) |
| **Solved Numericals** | [02-Solved-Numericals.md](02-Solved-Numericals.md) |
| **Key Concepts** | Generative vs. Discriminative, LDA, QDA, Mahalanobis Distance, Logistic Regression, IRLS / Newton–Raphson, Separating Hyperplanes |

---

## 1. Chapter Overview & Visual Architecture

Chapter 4 transitions from regression to classification with $K$ discrete classes, comparing **generative** models (LDA, QDA) that model class-conditional densities $P(\mathbf{X} \mid G=k)$ against **discriminative** models (Logistic Regression, Perceptron) that model posterior log-odds $P(G=k \mid \mathbf{X})$ directly. All three linear methods yield linear decision boundaries in $\mathbb{R}^p$, but differ in distributional assumptions, efficiency, and robustness.

```mermaid
flowchart LR
    X["Input Features x in R^p"] --> Gen["Generative: Model f_k(x) and Prior pi_k"]
    X --> Disc["Discriminative: Model Log-Odds Directly"]
    Gen --> LDA["LDA: Shared Sigma (Linear Boundary)"]
    Gen --> QDA["QDA: Distinct Sigma_k (Quadratic Boundary)"]
    Disc --> LogReg["Logistic Regression (Solved via IRLS)"]
    Disc --> Perc["Perceptron / Separating Hyperplanes"]
```

---

## 2. Beginner Intuition ("Why This Exists")

- **Why not just use OLS on $0/1$ class labels?** For $K \ge 3$ classes, encoding classes as $\{1, 2, 3\}$ imposes an artificial ordering; worse, OLS can predict probabilities outside $[0, 1]$ and suffers from **masking** (one class gets completely hidden between two others).
- **Generative vs. Discriminative mental model:**
  - **LDA/QDA** learn what each class "looks like" (its Gaussian ellipsoid $(\mathbf{\mu}_k, \mathbf{\Sigma}_k)$) and classify a new point by which ellipsoid is closest in Mahalanobis distance plus a prior bonus.
  - **Logistic Regression** skips modeling the feature distribution $P(\mathbf{X})$ entirely and focuses only on placing the separating hyperplane that maximizes conditional class likelihood.

---

## 3. Core Mathematics & Derivations

Let $\mathbf{x} \in \mathbb{R}^p$ be a feature vector, $\mathbf{X} \in \mathbb{R}^{N \times (p+1)}$ the design matrix (including a leading $1$ column for the intercept), and $G \in \{1, \dots, K\}$ the class label.

### 3.1 Generative Classification: LDA vs. QDA

Model class-conditional densities $f_k(\mathbf{x}) = \mathcal{N}(\mathbf{x} \mid \mathbf{\mu}_k, \mathbf{\Sigma}_k)$ with $\mathbf{\mu}_k \in \mathbb{R}^p$, $\mathbf{\Sigma}_k \in \mathbb{R}^{p \times p}$, and priors $\pi_k$ ($\sum_{k=1}^K \pi_k = 1$), then apply Bayes' Rule:

$$
P(G = k \mid \mathbf{X} = \mathbf{x}) = \frac{f_k(\mathbf{x}) \pi_k}{\sum_{l=1}^K f_l(\mathbf{x}) \pi_l}
$$

- **Linear Discriminant Analysis (LDA):** Assumes **shared covariance** $\mathbf{\Sigma}_k = \mathbf{\Sigma}$ across all $K$ classes. The quadratic term $\mathbf{x}^\top \mathbf{\Sigma}^{-1} \mathbf{x}$ cancels in $\log \frac{P(G=k \mid \mathbf{X}=\mathbf{x})}{P(G=l \mid \mathbf{X}=\mathbf{x})}$, leaving a **linear** discriminant function:

$$
\delta_k(\mathbf{x}) = \mathbf{x}^\top \mathbf{\Sigma}^{-1} \mathbf{\mu}_k - \frac{1}{2} \mathbf{\mu}_k^\top \mathbf{\Sigma}^{-1} \mathbf{\mu}_k + \log \pi_k
$$

- **Quadratic Discriminant Analysis (QDA):** Allows distinct $\mathbf{\Sigma}_k$ per class, keeping the $\mathbf{x}^\top \mathbf{\Sigma}_k^{-1} \mathbf{x}$ and $\log|\mathbf{\Sigma}_k|$ terms and producing a **quadratic** decision boundary (more flexible, higher variance, $O(K p^2)$ covariance parameters).

### 3.2 Discriminative Classification: Logistic Regression & IRLS

Models log-odds directly without assuming $\mathbf{X}$ is Gaussian:

$$
\log \frac{P(G=k \mid \mathbf{X}=\mathbf{x})}{P(G=K \mid \mathbf{X}=\mathbf{x})} = \beta_{k0} + \mathbf{\beta}_k^\top \mathbf{x}, \qquad k = 1, \dots, K-1
$$

For binary classification ($y_i \in \{0, 1\}$, $p_i = \sigma(\mathbf{x}_i^\top \mathbf{\beta})$), the log-likelihood is concave and solved by Newton–Raphson, which takes the exact form of **Iteratively Reweighted Least Squares (IRLS)** with weight matrix $\mathbf{W} = \operatorname{diag}(p_i(1 - p_i)) \in \mathbb{R}^{N \times N}$:

$$
\mathbf{\beta}^{\text{new}} = (\mathbf{X}^\top \mathbf{W} \mathbf{X})^{-1} \mathbf{X}^\top \mathbf{W} \mathbf{z}, \qquad \mathbf{z} = \mathbf{X}\mathbf{\beta}^{\text{old}} + \mathbf{W}^{-1}(\mathbf{y} - \mathbf{p})
$$

- **LDA vs. Logistic:** Both produce linear boundaries; LDA assumes Gaussian $\mathbf{X}$ (more statistically efficient when true), whereas Logistic Regression makes no assumption on $\mathbf{X}$ (more robust to non-Gaussian features and outliers).

### 3.3 Step-by-Step "Trivial" Details Explained

- **Why does $\mathbf{x}^\top \mathbf{\Sigma}^{-1} \mathbf{x}$ cancel in LDA?**
  Expanding the Gaussian log-density gives:

$$
\log f_k(\mathbf{x}) = -\frac{1}{2} \mathbf{x}^\top \mathbf{\Sigma}^{-1} \mathbf{x} + \mathbf{x}^\top \mathbf{\Sigma}^{-1} \mathbf{\mu}_k - \frac{1}{2}\mathbf{\mu}_k^\top \mathbf{\Sigma}^{-1} \mathbf{\mu}_k - \frac{1}{2}\log|\mathbf{\Sigma}| - \frac{p}{2}\log(2\pi)
$$

  Since $-\frac{1}{2}\mathbf{x}^\top \mathbf{\Sigma}^{-1} \mathbf{x}$ and $-\frac{1}{2}\log|\mathbf{\Sigma}|$ are **identical for every class $k$**, they drop out when comparing $\delta_k(\mathbf{x})$ vs. $\delta_l(\mathbf{x})$.

---

## 4. Algorithms, Failure Modes & Edge Cases

### IRLS Algorithm (Binary Logistic Regression)
1. Initialize $\mathbf{\beta} = \mathbf{0} \in \mathbb{R}^{p+1}$.
2. Compute $p_i = \frac{1}{1 + \exp(-\mathbf{x}_i^\top \mathbf{\beta})}$ and $\mathbf{W} = \operatorname{diag}(p_i(1 - p_i))$.
3. Form adjusted response $\mathbf{z} = \mathbf{X}\mathbf{\beta} + \mathbf{W}^{-1}(\mathbf{y} - \mathbf{p})$ and solve the weighted least-squares step $(\mathbf{X}^\top \mathbf{W} \mathbf{X}) \mathbf{\beta}^{\text{new}} = \mathbf{X}^\top \mathbf{W} \mathbf{z}$.
4. Repeat until $\Vert \mathbf{\beta}^{\text{new}} - \mathbf{\beta} \Vert_2 < \text{tol}$.

### Failure Modes & Edge Cases
- **Perfect separation in Logistic Regression:** If classes are linearly separable, the MLE pushes $\Vert \mathbf{\beta} \Vert_2 \to \infty$ (probabilities approach $0$ and $1$, $p_i(1-p_i) \to 0$, and $\mathbf{X}^\top \mathbf{W} \mathbf{X}$ becomes ill-conditioned). Fix with $\ell_2$ regularization (Ridge logistic) or early stopping.
- **Singular $\hat{\mathbf{\Sigma}}_k$ in QDA/LDA:** When $N_k \le p$ in any class, $\hat{\mathbf{\Sigma}}_k$ is singular and cannot be inverted. Fix via **Regularized Discriminant Analysis (RDA)**—shrinking $\hat{\mathbf{\Sigma}}_k$ toward $\hat{\mathbf{\Sigma}}$ or $\sigma^2 \mathbf{I}_p$.
- **Sigmoid overflow:** Computing $e^{z}$ for large $z > 0$ overflows `float64`; use the numerically stable form $\sigma(z) = \frac{1}{1 + e^{-z}}$ for $z \ge 0$ and $\frac{e^z}{1 + e^z}$ for $z < 0$.

---

## 5. Lab & Companion Walkthrough

- **Python Lab ([ch04_classification.py](ch04_classification.py)):** Computes the 2D LDA decision boundary $\mathbf{w}^\top \mathbf{x} + b = 0$ for two classes with shared covariance $\mathbf{\Sigma}$ and verifies that it passes orthogonally through the midpoint $[1.0, 2.0]^\top$.
- **Solved Numericals ([02-Solved-Numericals.md](02-Solved-Numericals.md)):**
  - *Type 1:* Hand-calculating 1D and 2D LDA discriminant functions $\delta_k(\mathbf{x})$ and solving for the exact separating hyperplane.

---

## 6. Summary & Key Takeaways

- **LDA** assumes Gaussian classes with shared $\mathbf{\Sigma}$, yielding linear boundaries $\delta_k(\mathbf{x})$ via cancellation of $\mathbf{x}^\top \mathbf{\Sigma}^{-1} \mathbf{x}$.
- **QDA** allows per-class $\mathbf{\Sigma}_k$, yielding quadratic boundaries at the cost of $O(Kp^2)$ parameters and higher variance.
- **Logistic Regression** models log-odds directly and is fit via **IRLS** (Newton–Raphson), avoiding distributional assumptions on $\mathbf{X}$ but diverging under linear separability without regularization.

---

← [Previous: Ch 1–3 — Linear Models & Shrinkage](../Ch01-03-Linear-Models-and-Shrinkage/01-Chapter-Notes.md) | [Module Index](../README.md) | [Next: Ch 5–6 — Splines & Kernel Smoothing →](../Ch05-06-Basis-Splines-and-Kernel-Smoothing/01-Chapter-Notes.md)
