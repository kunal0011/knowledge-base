# Chapters 11–12: Neural Networks & Support Vector Machines

| Field | Details |
| :--- | :--- |
| **Module** | [ESL Module Index](../README.md) |
| **Book Chapters** | Hastie, Tibshirani, Friedman, *ESL* (2nd Ed.), Ch. 11–12 |
| **Prerequisites** | [Ch 9–10: Trees & Boosting](../Ch09-10-Additive-Models-Trees-and-Boosting/01-Chapter-Notes.md), [Convex Optimization (Boyd)](../../AI-Convex-Optimization-Boyd-Vandenberghe/README.md) |
| **Companion Lab** | [ch11_12_svm_nn.py](ch11_12_svm_nn.py) |
| **Solved Numericals** | [02-Solved-Numericals.md](02-Solved-Numericals.md) |
| **Key Concepts** | MLP, Backpropagation, Weight Decay vs. Early Stopping, Soft-Margin SVM, Hinge Loss, Kernel Trick, RKHS, Support Vector Regression (SVR) |

---

## 1. Chapter Overview & Visual Architecture

Chapters 11–12 present two distinct paradigms for learning flexible nonlinear decision boundaries: **Neural Networks (MLPs)**, which learn adaptive linear combinations of features passed through smooth nonlinearities via non-convex backpropagation, and **Support Vector Machines (SVMs)**, which solve a convex maximum-margin quadratic program in a potentially infinite-dimensional Reproducing Kernel Hilbert Space (RKHS) via the **Kernel Trick**.

```mermaid
flowchart LR
    X["Input x in R^p"] --> NN["Ch 11: Neural Network (Learned Hidden Basis sigma(W x))"]
    X --> SVM["Ch 12: SVM (Fixed Kernel K(x_i, x_j) = <h(x_i), h(x_j)>)"]
    NN --> RegNN["Non-Convex: Weight Decay / Early Stopping"]
    SVM --> Primal["Primal: Hinge Loss + L2 Margin"]
    SVM --> Dual["Dual QP: Sparse Support Vectors (alpha_i > 0)"]
```

---

## 2. Beginner Intuition ("Why This Exists")

- **Neural Networks:** Instead of hand-crafting spline bases (Ch. 5), an MLP *learns* $M$ ridge-function features $Z_m = \sigma(\alpha_{0m} + \mathbf{\alpha}_m^\top \mathbf{x})$ jointly with the output weights—escaping fixed-grid basis blow-up in higher dimensions, at the cost of a non-convex loss surface.
- **Support Vector Machines:** If two classes are separable, infinitely many hyperplanes achieve $0$ training error. Which one generalizes best? The one with the **widest street (maximum margin)** between the classes! And if the data isn't linearly separable in $\mathbb{R}^p$, mapping $\mathbf{x} \mapsto h(\mathbf{x})$ into a higher-dimensional space lets a linear hyperplane separate it—while the **Kernel Trick** computes inner products $\langle h(\mathbf{x}_i), h(\mathbf{x}_j) \rangle$ without ever materializing $h(\mathbf{x})$.

---

## 3. Core Mathematics & Derivations

Let $\mathbf{X} \in \mathbb{R}^{N \times p}$ be the input matrix, $\mathbf{y} \in \{-1, +1\}^N$ the binary labels, $\mathbf{A} \in \mathbb{R}^{p \times M}$ the hidden-layer weight matrix, and $\mathbf{B} \in \mathbb{R}^{M \times K}$ the output-layer weight matrix.

### 3.1 Neural Networks & Regularization (Chapter 11)

- **Single-Hidden-Layer MLP:** For $M$ hidden units and $K$ outputs:

$$
\mathbf{z} = \sigma(\mathbf{\alpha}_0 + \mathbf{A}^\top \mathbf{x}) \in \mathbb{R}^M, \qquad f_k(\mathbf{x}) = g_k(\beta_{0k} + \mathbf{\beta}_k^\top \mathbf{z})
$$

- **Non-Convexity & Symmetry:** Permuting the $M$ hidden units (or flipping signs for odd activations like $\tanh$) gives identical network outputs, creating $M! \cdot 2^M$ equivalent local minima.
- **Early Stopping vs. Weight Decay:** Stopping gradient descent early implicitly shrinks small-eigenvalue directions of the Hessian—acting similarly to $\ell_2$ weight decay $\lambda \Vert \mathbf{\theta} \Vert_2^2$.

### 3.2 Support Vector Machines & Kernels (Chapter 12)

- **Primal Soft-Margin SVM:** With slack variables $\mathbf{\xi} \in \mathbb{R}_{\ge 0}^N$ and cost parameter $C > 0$:

$$
\min_{\mathbf{\beta}, \beta_0, \mathbf{\xi}} \; \frac{1}{2}\Vert \mathbf{\beta} \Vert_2^2 + C \sum_{i=1}^N \xi_i \quad \text{s.t.} \quad y_i(\mathbf{x}_i^\top \mathbf{\beta} + \beta_0) \ge 1 - \xi_i, \; \xi_i \ge 0
$$

- **Hinge Loss View:** Eliminating $\xi_i = [1 - y_i f(\mathbf{x}_i)]_+$ shows the primal is identical to regularized empirical risk minimization (with $\lambda = 1/C$):

$$
\min_{\mathbf{\beta}, \beta_0} \; \sum_{i=1}^N \big[1 - y_i f(\mathbf{x}_i)\big]_+ + \frac{\lambda}{2} \Vert \mathbf{\beta} \Vert_2^2
$$

- **Dual & Kernel Trick:** The Lagrangian dual over $\mathbf{\alpha} \in \mathbb{R}^N$ ($0 \le \alpha_i \le C$, $\sum_i \alpha_i y_i = 0$) depends only on inner products $\langle h(\mathbf{x}_i), h(\mathbf{x}_j) \rangle = K(\mathbf{x}_i, \mathbf{x}_j)$, yielding classifier $f(\mathbf{x}) = \sum_{i \in \text{SV}} \alpha_i y_i K(\mathbf{x}_i, \mathbf{x}) + \beta_0$:
  - **Polynomial Kernel:** $K(\mathbf{x}, \mathbf{x}') = (1 + \langle \mathbf{x}, \mathbf{x}' \rangle)^d$
  - **RBF (Gaussian) Kernel:** $K(\mathbf{x}, \mathbf{x}') = \exp(-\gamma \Vert \mathbf{x} - \mathbf{x}' \Vert_2^2)$ (infinite-dimensional RKHS)
- **Support Vector Regression (SVR):** Uses $\epsilon$-insensitive loss $|y - f(\mathbf{x})|_\epsilon = \max(0, |y - f(\mathbf{x})| - \epsilon)$ (points inside the $\epsilon$-tube pay $0$ penalty).

### 3.3 Step-by-Step "Trivial" Details Explained

- **Why is Hinge Loss $[1 - y f(\mathbf{x})]_+$ a *continuous convex upper bound* on 0–1 classification error $I(y f(\mathbf{x}) < 0)$?**
  - When $y f(\mathbf{x}) < 0$ (misclassified), $1 - y f(\mathbf{x}) > 1 \ge 1 = I(y f(\mathbf{x}) < 0)$.
  - When $y f(\mathbf{x}) \ge 0$ (correct), $[1 - y f(\mathbf{x})]_+ \ge 0 = I(y f(\mathbf{x}) < 0)$.
  And $\max(0, 1 - z)$ is the pointwise maximum of two linear functions ($0$ and $1 - z$), so it is **convex**!

---

## 4. Algorithms, Failure Modes & Edge Cases

### SVM Training & Prediction Workflow
1. Standardize features $\mathbf{X}$ (crucial for RBF/polynomial kernels so $\Vert \mathbf{x} - \mathbf{x}' \Vert_2^2$ is not dominated by one large-scale feature).
2. Solve the convex dual QP (e.g., via SMO) to obtain sparse dual weights $\alpha_i > 0$ (Support Vectors).
3. Compute $\beta_0$ from any margin support vector ($0 < \alpha_i < C$) where $y_i f(\mathbf{x}_i) = 1$.

### Failure Modes & Edge Cases
- **Large-$N$ kernel bottleneck:** Forming the Gram matrix $\mathbf{K} \in \mathbb{R}^{N \times N}$ costs $O(N^2)$ memory and $O(N^2\text{--}N^3)$ time; for $N > 10^5$, use linear SVMs or Random Fourier Features.
- **RBF $\gamma$ too large:** As $\gamma \to \infty$, $K(\mathbf{x}_i, \mathbf{x}_j) \to \delta_{ij}$ ($\mathbf{K} \to \mathbf{I}_N$), causing severe overfitting (each training point becomes an isolated island).
- **Vanishing gradients in sigmoid MLPs:** Saturating $\sigma(z)$ has $\sigma'(z) \approx 0$ when weights are initialized too large; standardize inputs and initialize weights small near $0$.

---

## 5. Lab & Companion Walkthrough

- **Python Lab ([ch11_12_svm_nn.py](ch11_12_svm_nn.py)):** Verifies the Hinge + $\ell_2$ objective ($1.40$) on a 2-point example and evaluates an RBF kernel predictor $f(0.2) < 0$ from support vectors.
- **Solved Numericals ([02-Solved-Numericals.md](02-Solved-Numericals.md)):**
  - *Type 1:* Computing Hinge Loss + $\ell_2$ penalty and identifying support vectors.
  - *Type 2:* Building an RBF kernel matrix $\mathbf{K}$ and evaluating the margin prediction at a test point.

---

## 6. Summary & Key Takeaways

- **MLPs** learn adaptive hidden-layer representations via backpropagation, regularized by weight decay or early stopping.
- **SVMs** maximize the geometric margin (equivalently minimizing Hinge Loss + $\ell_2$ penalty) with a convex dual that depends only on support vectors ($\alpha_i > 0$).
- **The Kernel Trick** ($K(\mathbf{x}, \mathbf{x}')$) enables nonlinear decision boundaries in high/infinite-dimensional spaces without explicit feature expansion.

---

← [Previous: Ch 9–10 — Trees & Boosting](../Ch09-10-Additive-Models-Trees-and-Boosting/01-Chapter-Notes.md) | [Module Index](../README.md) | [Next: Ch 13–14 — Unsupervised Learning →](../Ch13-14-Unsupervised-PCA-ICA-Clustering/01-Chapter-Notes.md)
