# Chapters 9–11: Linear Discriminant Analysis, Logistic Regression, and Linear/Bayesian Linear Regression

| Field | Details |
| :--- | :--- |
| **Module** | [README](../README.md) |
| **Book Chapters** | Kevin P. Murphy, *Probabilistic Machine Learning: An Introduction* (Vol. 1, MIT Press, 2022), Part II (Ch. 9–11) |
| **Prerequisites** | [Ch 1–3: Probability](../Ch01-03-Probability-and-Distributions/01-Chapter-Notes.md), [Ch 4–6: Statistics](../Ch04-06-Statistics-Decision-InfoTheory/01-Chapter-Notes.md), [Ch 7–8: Linear Algebra & Optimization](../Ch07-08-LinearAlgebra-and-Optimization/01-Chapter-Notes.md) |
| **Companion Lab** | [ch09_11_linear_models_pytorch.py](ch09_11_linear_models_pytorch.py) |
| **Quiz & Solutions** | [02-Quiz-and-Solutions.md](02-Quiz-and-Solutions.md) |
| **Key Concepts** | GDA (LDA/QDA), Naive Bayes, Logistic/Softmax Regression, IRLS, Ridge/Lasso, Bayesian Linear Regression, Evidence Approximation |

---

## 1. Chapter Overview & Visual Architecture

Part II's second half builds every classical linear model for classification and regression, highlighting the duality between **generative** and **discriminative** modeling. Chapter 9 models class-conditional feature densities $p(\mathbf{x} \mid y=c)$ (LDA, QDA, Naive Bayes) and shows that tied-covariance LDA collapses algebraically to Softmax. Chapter 10 models $p(y \mid \mathbf{x})$ directly via convex NLL minimization (Logistic/Softmax Regression and IRLS), while Chapter 11 unifies OLS, Ridge, and full Bayesian Linear Regression via Ch. 3's Linear-Gaussian theorem.

```mermaid
flowchart LR
    Gen["Generative: p(x given y) p(y)"] -->|"Tied Sigma_c = Sigma"| Soft["Softmax / Linear Boundary (Ch. 9)"]
    Disc["Discriminative: Direct p(y given x)"] -->|"Convex NLL + IRLS"| Soft
    LinReg["Linear Regression y = Xw + eps"] -->|"Gaussian Prior on w"| BayesLR["Bayesian LR: Posterior p(w given D) (Ch. 11)"]
    BayesLR -->|"MAP Point Estimate"| Ridge["Ridge Regression (lambda = sigma^2 / tau^2)"]
    BayesLR -->|"Integrate out w"| Pred["Predictive Variance: sigma^2 + x*^T V_N x*"]
```

---

## 2. Beginner Intuition ("Why This Exists")

- **Generative vs. Discriminative Classification:** If you model how each class generates features $\mathbf{x}$ (LDA), you need fewer samples ($O(\log D)$) when the Gaussian assumption holds, and you can detect outliers via $p(\mathbf{x})$. If the Gaussian assumption is wrong, modeling $p(y \mid \mathbf{x})$ directly (Logistic Regression) achieves lower asymptotic error.
- **Why Bayesian Linear Regression beats point estimates:** Standard Ridge gives a single weight vector $\hat{\mathbf{w}}$ that predicts with the same confidence everywhere—even far outside the training distribution. Bayesian Linear Regression propagates parameter covariance $V_N$ into predictive variance $\sigma^2 + \mathbf{x}_*^T V_N \mathbf{x}_*$, so uncertainty grows naturally in out-of-distribution regions.

---

## 3. Core Mathematics & Derivations

### 3.1 Gaussian Discriminant Analysis: QDA, LDA & Naive Bayes (Ch. 9)

Assume class priors $p(y=c) = \pi_c$ and $\mathbf{x} \mid (y=c) \sim \mathcal{N}(\mathbf{\mu}_c, \Sigma_c)$ with $\mathbf{x}, \mathbf{\mu}_c \in \mathbb{R}^D$ and $\Sigma_c \in \mathbb{R}^{D \times D}$. By Bayes' rule:

$$
\log p(y=c \mid \mathbf{x}) = \log \pi_c - \frac{1}{2}\log |\Sigma_c| - \frac{1}{2}(\mathbf{x} - \mathbf{\mu}_c)^T \Sigma_c^{-1}(\mathbf{x} - \mathbf{\mu}_c) + \text{const}
$$

- **QDA (Quadratic Discriminant Analysis):** Each class has its own $\Sigma_c$, keeping the quadratic $\mathbf{x}^T \Sigma_c^{-1} \mathbf{x}$ term and producing curved (ellipsoidal/parabolic) boundaries. Parameters: $O(C D^2)$ (can overfit when $D$ is large).
- **LDA (Linear Discriminant Analysis, tied $\Sigma_c = \Sigma$):** Expand the quadratic:

$$
-\frac{1}{2}(\mathbf{x} - \mathbf{\mu}_c)^T \Sigma^{-1}(\mathbf{x} - \mathbf{\mu}_c) = -\frac{1}{2}\mathbf{x}^T \Sigma^{-1}\mathbf{x} + \mathbf{\mu}_c^T \Sigma^{-1}\mathbf{x} - \frac{1}{2}\mathbf{\mu}_c^T \Sigma^{-1}\mathbf{\mu}_c
$$

Because $-\frac{1}{2}\mathbf{x}^T \Sigma^{-1}\mathbf{x}$ does **not** depend on $c$, it cancels in the Softmax normalizer. Thus:

$$
p(y = c \mid \mathbf{x}) = \text{softmax}\big(\mathbf{w}_c^T \mathbf{x} + b_c\big), \qquad \mathbf{w}_c = \Sigma^{-1}\mathbf{\mu}_c, \quad b_c = -\frac{1}{2}\mathbf{\mu}_c^T \Sigma^{-1}\mathbf{\mu}_c + \log \pi_c
$$

- **Naive Bayes (Ch. 9.3):** Further assumes conditional independence given $y$: $p(\mathbf{x} \mid y=c) = \prod_{d=1}^D p(x_d \mid y=c)$ (diagonal $\Sigma_c$), reducing parameters to $O(C D)$.

### 3.2 Binary Logistic Regression: Gradient, Hessian & IRLS (Ch. 10)

Let design matrix $X \in \mathbb{R}^{N \times D}$, weights $\mathbf{w} \in \mathbb{R}^D$, targets $\mathbf{y} \in \{0, 1\}^N$, and $\mu_i = \sigma(\mathbf{w}^T \mathbf{x}_i) \in (0, 1)$. The $L_2$-regularized negative log-likelihood is:

$$
J(\mathbf{w}) = -\sum_{i=1}^N \big[y_i \ln \mu_i + (1 - y_i)\ln(1 - \mu_i)\big] + \frac{\lambda}{2}\Vert \mathbf{w}\Vert_2^2
$$

Differentiating once (using $\sigma'(z) = \sigma(z)(1-\sigma(z)) = \mu(1-\mu)$):

$$
\nabla_{\mathbf{w}} J(\mathbf{w}) = \sum_{i=1}^N (\mu_i - y_i)\mathbf{x}_i + \lambda \mathbf{w} = X^T(\mathbf{\mu} - \mathbf{y}) + \lambda \mathbf{w} \in \mathbb{R}^D
$$

Differentiating a second time:

$$
H(\mathbf{w}) = \nabla_{\mathbf{w}}^2 J(\mathbf{w}) = \sum_{i=1}^N \mu_i(1 - \mu_i)\mathbf{x}_i \mathbf{x}_i^T + \lambda I_D = X^T S X + \lambda I_D \in \mathbb{R}^{D \times D}, \qquad S = \text{diag}\big(\mu_i(1 - \mu_i)\big)
$$

Since $\mu_i(1-\mu_i) > 0$, $S \succ 0 \implies X^T S X \succeq 0$ everywhere—proving **global convexity**.
**IRLS (Iteratively Reweighted Least Squares):** Newton's update $\mathbf{w}_{t+1} = \mathbf{w}_t - H^{-1}\nabla J$ can be rewritten as solving a weighted Ridge problem at every iteration.

#### Generative (LDA) vs. Discriminative (Logistic Regression)
- **Asymptotic Error ($N \to \infty$):** If the Gaussian assumption is **wrong**, Logistic Regression achieves strictly lower asymptotic error because it makes no assumption about $p(\mathbf{x})$.
- **Small-$N$ Sample Efficiency:** If the Gaussian assumption is **roughly true**, LDA converges in $O(\log D)$ samples vs. $O(D)$ for Logistic Regression (Ng & Jordan, 2002).

### 3.3 Exact Bayesian Linear Regression Posterior (Ch. 11.7)

Given prior $\mathbf{w} \sim \mathcal{N}(\mathbf{w}_0, V_0)$ ($V_0 \in \mathbb{R}^{D \times D}$) and likelihood $\mathbf{y} \mid X, \mathbf{w} \sim \mathcal{N}(X\mathbf{w}, \sigma^2 I_N)$, applying Ch. 3's Linear-Gaussian theorem gives $\mathbf{w} \mid \mathcal{D} \sim \mathcal{N}(\mathbf{w}_N, V_N)$:

$$
V_N^{-1} = V_0^{-1} + \frac{1}{\sigma^2} X^T X, \qquad \mathbf{w}_N = V_N \left(V_0^{-1}\mathbf{w}_0 + \frac{1}{\sigma^2} X^T \mathbf{y}\right)
$$

**Connection to Ridge:** Setting $\mathbf{w}_0 = \mathbf{0}$ and $V_0 = \tau^2 I_D$ gives $\mathbf{w}_N = \big(X^T X + \frac{\sigma^2}{\tau^2} I_D\big)^{-1} X^T \mathbf{y}$—exact **Ridge Regression** with $\lambda = \sigma^2 / \tau^2$.

### 3.4 Posterior Predictive Distribution (Epistemic + Aleatoric Uncertainty)

For a new query $\mathbf{x}_* \in \mathbb{R}^D$, $y_* = \mathbf{w}^T \mathbf{x}_* + \epsilon_*$ ($\epsilon_* \sim \mathcal{N}(0, \sigma^2)$). Because $\mathbf{w} \mid \mathcal{D} \sim \mathcal{N}(\mathbf{w}_N, V_N)$ and $\epsilon_*$ are independent Gaussians:

$$
p(y_* \mid \mathbf{x}_*, \mathcal{D}) = \mathcal{N}\Big(\mathbf{w}_N^T \mathbf{x}_*,\;\; \underbrace{\sigma^2}_{\text{aleatoric noise}} + \underbrace{\mathbf{x}_*^T V_N \mathbf{x}_*}_{\text{epistemic uncertainty}}\Big)
$$

As $\mathbf{x}_*$ moves far away from the training cluster, $\mathbf{x}_*^T V_N \mathbf{x}_*$ grows quadratically, naturally signaling high uncertainty.

### 3.5 Evidence Approximation (Empirical Bayes, Ch. 11.7.4)

The log marginal likelihood $\log p(\mathbf{y} \mid X, \alpha, \beta)$ (where $\alpha = 1/\tau^2$, $\beta = 1/\sigma^2$) automatically tunes $(\alpha, \beta)$ without a validation set, balancing data fit against Occam's razor complexity $-\frac{1}{2}\log |\alpha I_D + \beta X^T X|$.

### 3.6 Worked Numericals

#### Numerical 1: 1D Bayesian Linear Regression Posterior & Predictive
Prior $w \sim \mathcal{N}(0, 2)$ ($\tau^2 = 2$), noise $\sigma^2 = 1$, and two observations $(x_1, y_1) = (1, 2)$, $(x_2, y_2) = (2, 4)$. Find $p(w \mid \mathcal{D})$ and $p(y_* \mid x_* = 3, \mathcal{D})$.

**Solution:**
1. $X^T X = 1^2 + 2^2 = 5$, $X^T \mathbf{y} = 1(2) + 2(4) = 10$.
2. Posterior precision: $V_N^{-1} = \frac{1}{2} + \frac{5}{1} = 5.5 = \frac{11}{2} \implies V_N = \frac{2}{11} \approx 0.1818$.
3. Posterior mean: $w_N = \frac{2}{11}(0 + 10) = \frac{20}{11} \approx 1.8182$.
4. Predictive at $x_* = 3$:
   - Mean: $3 \times \frac{20}{11} = \frac{60}{11} \approx \mathbf{5.4545}$.
   - Variance: $\sigma^2 + x_*^2 V_N = 1 + 9 \cdot \frac{2}{11} = \frac{29}{11} \approx \mathbf{2.6364}$.

---

## 4. Algorithms, Failure Modes & Edge Cases

### 4.1 IRLS (Newton's Method for Logistic Regression)
1. Initialize $\mathbf{w}_0 = \mathbf{0} \in \mathbb{R}^D$.
2. Compute $\mathbf{\mu} = \sigma(X \mathbf{w}_t)$ and diagonal weights $S_{ii} = \mu_i(1 - \mu_i)$.
3. Form Hessian $H = X^T S X + \lambda I_D$ and gradient $\mathbf{g} = X^T(\mathbf{\mu} - \mathbf{y}) + \lambda \mathbf{w}_t$.
4. Solve $H \Delta \mathbf{w} = -\mathbf{g}$ via Cholesky and update $\mathbf{w}_{t+1} = \mathbf{w}_t + \Delta \mathbf{w}$ until $\Vert \mathbf{g}\Vert_2 < \epsilon$.

### 4.2 Failure Modes & Edge Cases

- **Pitfall 1 — Separable Data in Logistic Regression:** With $\lambda = 0$ on linearly separable data, MLE drives $\Vert \mathbf{w}\Vert_2 \to \infty$ (step-function logits); always regularize.
- **Pitfall 2 — Prior-to-Likelihood Scale in Ridge:** Ridge penalty $\lambda$ corresponds to noise-to-prior variance ratio $\sigma^2 / \tau^2$, *not* $\tau^2 / \sigma^2$.
- **Pitfall 3 — QDA Singularity when $N_c \le D$:** Estimating a full $D \times D$ covariance $\Sigma_c$ per class fails when a class has fewer samples than features; use LDA (pooled $\Sigma$), Naive Bayes, or regularized shrinkage.

---

## 5. Lab & Companion Walkthrough

- **PyTorch Verification Lab ([ch09_11_linear_models_pytorch.py](ch09_11_linear_models_pytorch.py)):** Verifies LDA's equivalence to Softmax under tied covariances, tests IRLS Newton convergence and Hessian PSD for Logistic Regression, and visualizes Bayesian Linear Regression predictive uncertainty growth out-of-distribution.
- **Quiz & Solutions ([02-Quiz-and-Solutions.md](02-Quiz-and-Solutions.md)):** Practice problems on LDA vs. QDA parameter counts, Logistic Regression convexity, and Bayesian Linear Regression updates.

---

## 6. Summary, Key Takeaways & Navigation

- **LDA $\to$ Softmax:** Tied-covariance Gaussian class conditionals yield linear decision boundaries identical in form to Softmax regression.
- **Convexity of Logistic Regression:** The Hessian $H(\mathbf{w}) = X^T S X + \lambda I_D$ is always positive semidefinite, guaranteeing a unique global optimum.
- **Bayesian Linear Regression:** Exact Gaussian posterior $p(\mathbf{w} \mid \mathcal{D})$ recovers Ridge at the mode while adding epistemic uncertainty $\mathbf{x}_*^T V_N \mathbf{x}_*$ to predictions.

**Checklist:**
- [ ] Derive LDA $\to$ Softmax weights $\mathbf{w}_c = \Sigma^{-1}\mathbf{\mu}_c$ and $b_c$.
- [ ] Prove Logistic Regression convexity via $H(\mathbf{w}) = X^T S X \succeq 0$.
- [ ] Run [ch09_11_linear_models_pytorch.py](ch09_11_linear_models_pytorch.py) to verify Bayesian LR and IRLS Hessian PSD.

---

← [Previous: Ch 7–8 Linear Algebra & Optimization](../Ch07-08-LinearAlgebra-and-Optimization/01-Chapter-Notes.md) | [Module Index](../README.md) | [Next: Ch 12–15 Deep Neural Networks](../Ch12-15-Deep-Neural-Networks/01-Chapter-Notes.md) →
