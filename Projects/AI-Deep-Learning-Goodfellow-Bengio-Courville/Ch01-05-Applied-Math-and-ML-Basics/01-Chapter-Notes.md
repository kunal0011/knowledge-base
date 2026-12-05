# Chapters 1–5: Applied Math, Numerical Computation & ML Basics

| Field | Details |
|---|---|
| **Module** | [Deep Learning — Goodfellow, Bengio & Courville](../README.md) |
| **Book Chapters** | Part I, Chapters 1–5 (Introduction, Linear Algebra, Probability & Information Theory, Numerical Computation, Machine Learning Basics) |
| **Prerequisites** | [Linear Algebra](../../AI-Linear-Algebra-Gilbert-Strang/README.md), [Probability](../../AI-Probability-Blitzstein-Hwang-Stat110/README.md), [Convex Optimization](../../AI-Convex-Optimization-Boyd-Vandenberghe/README.md) |
| **Companion Lab** | [ch01_05_math_ml.py](ch01_05_math_ml.py) |
| **Solved Numericals** | [02-Solved-Numericals.md](02-Solved-Numericals.md) |
| **Key Concepts** | SVD, Moore-Penrose pseudoinverse, condition number, Hessian curvature, log-sum-exp, capacity, bias-variance, MLE/MAP & KL equivalence |

---

## 1. Chapter Overview & Visual Architecture

Part I establishes the mathematical and numerical foundation required to train deep networks reliably. It bridges abstract linear algebra and probability theory with finite-precision floating-point arithmetic, showing why exact equations can fail on real hardware and how statistical learning theory governs generalization from finite training data.

```mermaid
flowchart LR
    LA["Linear Algebra (Ch 2): SVD & Pseudoinverse"] --> NC["Numerical Computation (Ch 4): Conditioning & Overflow"]
    PR["Probability & Info Theory (Ch 3): KL & Cross-Entropy"] --> ML["ML Basics (Ch 5): MLE, MAP & Capacity"]
    NC --> GD["Stable Gradient Descent & Log-Sum-Exp"]
    ML --> GD
    GD --> DL["Part II: Deep Feedforward Networks"]
```

---

## 2. Beginner Intuition ("Why This Exists")

Before building deep neural networks, Goodfellow et al. lay down three mathematical pillars every practitioner needs:
1. **Linear Algebra (Ch 2):** Data is stored in matrices and tensors; SVD and eigendecomposition reveal how linear transformations stretch, rotate, or collapse space.
2. **Probability & Information Theory (Ch 3):** Models output probability distributions, and KL divergence / cross-entropy measure how far our model is from the true data distribution.
3. **Numerical Computation (Ch 4) & ML Basics (Ch 5):** Computers use finite-precision floating point! Even mathematically exact formulas can overflow, underflow, or amplify rounding errors unless we monitor **condition numbers** and balance **model capacity vs. generalization**.

---

## 3. Core Mathematics & Derivations

### 3.1 Moore-Penrose Pseudoinverse & Conditioning

For a non-square or singular matrix $\mathbf{A} \in \mathbb{R}^{m \times n}$ with SVD $\mathbf{A} = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^\top$ (where $\mathbf{U} \in \mathbb{R}^{m \times m}$, $\mathbf{\Sigma} \in \mathbb{R}^{m \times n}$, $\mathbf{V} \in \mathbb{R}^{n \times n}$):

$$
\mathbf{A}^+ = \mathbf{V}\mathbf{\Sigma}^+\mathbf{U}^\top \in \mathbb{R}^{n \times m},
$$

where $\mathbf{\Sigma}^+$ takes the reciprocal of every nonzero singular value $\sigma_i > 0$ and transposes.

- **Condition Number:** $\kappa(\mathbf{A}) = \frac{\sigma_{\max}(\mathbf{A})}{\sigma_{\min}(\mathbf{A})}$. Large $\kappa(\mathbf{A})$ means tiny input or rounding errors get amplified by $\kappa(\mathbf{A})$ when solving $\mathbf{A}\mathbf{x} = \mathbf{b}$ ($\mathbf{x} \in \mathbb{R}^n$, $\mathbf{b} \in \mathbb{R}^m$).

### 3.2 Second-Order Taylor Expansion & Hessian

For scalar loss $f(\mathbf{x})$ ($\mathbf{x} \in \mathbb{R}^d$) near $\mathbf{x}_0$ with gradient $\mathbf{g} = \nabla_{\mathbf{x}} f(\mathbf{x}_0) \in \mathbb{R}^d$ and Hessian $\mathbf{H} \in \mathbb{R}^{d \times d}$ ($\mathbf{H}_{ij} = \frac{\partial^2 f}{\partial x_i \partial x_j}$):

$$
f(\mathbf{x}_0 - \epsilon \mathbf{g}) \approx f(\mathbf{x}_0) - \epsilon \Vert \mathbf{g} \Vert_2^2 + \frac{1}{2}\epsilon^2 \mathbf{g}^\top \mathbf{H} \mathbf{g}.
$$

Optimal step size along $-\mathbf{g}$ is $\epsilon^* = \frac{\mathbf{g}^\top \mathbf{g}}{\mathbf{g}^\top \mathbf{H} \mathbf{g}}$ (when $\mathbf{g}^\top \mathbf{H}\mathbf{g} > 0$).

### 3.3 Capacity, Overfitting, MLE & KL Equivalence

- **No Free Lunch Theorem:** Averaged over *all* possible data-generating distributions, every classification algorithm has the same error rate on unobserved points. We succeed only because real-world distributions have structure (smoothness, hierarchy, locality).
- **MLE minimizes KL Divergence:** For dataset $\{\mathbf{x}^{(1)}, \dots, \mathbf{x}^{(m)}\}$ with $\mathbf{x}^{(i)} \in \mathbb{R}^d$ and parameters $\mathbf{\theta} \in \mathbb{R}^p$:

$$
\mathbf{\theta}_{\text{MLE}} = \arg\max_{\mathbf{\theta}} \sum_{i=1}^m \ln p_{\text{model}}(\mathbf{x}^{(i)}; \mathbf{\theta}) = \arg\min_{\mathbf{\theta}} D_{\text{KL}}\big(\hat{p}_{\text{data}} \Vert p_{\text{model}}\big).
$$

### 3.4 Step-by-Step "Trivial" Details Explained

1. **Why does $\epsilon > \frac{2}{\lambda_{\max}(\mathbf{H})}$ cause gradient descent to diverge?**
   Along the eigenvector $\mathbf{v}$ of $\mathbf{H}$ with eigenvalue $\lambda$, a gradient step multiplies the error by $(1 - \epsilon \lambda)$. For convergence we need $|1 - \epsilon \lambda| < 1 \iff 0 < \epsilon \lambda < 2 \iff \epsilon < \frac{2}{\lambda_{\max}}$. If $\lambda_{\max}$ is huge (steep curvature), only tiny learning rates are safe!
2. **Why is minimizing Cross-Entropy identical to minimizing KL divergence?**
   $D_{\text{KL}}(\hat{p}_{\text{data}} \Vert p_{\text{model}}) = \mathbb{E}_{\hat{p}}[\ln \hat{p}_{\text{data}}(\mathbf{x})] - \mathbb{E}_{\hat{p}}[\ln p_{\text{model}}(\mathbf{x})]$. The first term $-H(\hat{p}_{\text{data}})$ does **not** depend on $\mathbf{\theta}$, so its gradient w.r.t. $\mathbf{\theta}$ is zero!
3. **Why does log-sum-exp avoid overflow/underflow?**
   Computing $\ln \sum_i e^{z_i}$ directly overflows for $z_i = 1000$. Factoring out $a = \max_i z_i$ gives $a + \ln \sum_i e^{z_i - a}$, where every exponent $z_i - a \le 0$ (so $e^{z_i - a} \in (0, 1]$) and at least one term equals $e^0 = 1$, preventing both overflow and underflow!

---

## 4. Algorithms, Failure Modes & Edge Cases

### 4.1 Numerically Stable Softmax & Log-Sum-Exp

Given logits $\mathbf{z} \in \mathbb{R}^{B \times K}$:
1. Compute row-wise maximum $a_b = \max_k z_{b,k}$ ($\mathbf{a} \in \mathbb{R}^{B \times 1}$).
2. Shift logits: $\tilde{z}_{b,k} = z_{b,k} - a_b \le 0$.
3. Compute $\text{LSE}(\mathbf{z})_b = a_b + \ln \sum_{k=1}^K \exp(\tilde{z}_{b,k})$.
4. Compute $\log \text{softmax}(\mathbf{z})_{b,k} = \tilde{z}_{b,k} - \ln \sum_{j=1}^K \exp(\tilde{z}_{b,j})$.

### 4.2 Failure Modes & Edge Cases

- **Overflow / Underflow in Float32:** Naive $\exp(z_i)$ overflows to `inf` for $z_i > 88.7$ in `float32` ($> 709.7$ in `float64`) and underflows to `0.0` for $z_i < -103.9$, producing `NaN` in `0 / 0` or `inf / inf`. Always use shifted log-sum-exp.
- **Rank Deficiency & Pseudoinverse Instability:** When $\sigma_{\min}(\mathbf{A}) \approx 10^{-15}$ due to collinear features, $\mathbf{A}^+$ amplifies noise by $1/\sigma_{\min}$. Truncate singular values below a tolerance $\tau \cdot \sigma_{\max}$ or add Tikhonov damping $(\mathbf{A}^\top \mathbf{A} + \lambda \mathbf{I})^{-1}\mathbf{A}^\top$.
- **Ill-Conditioned Hessian Ravines:** When $\kappa(\mathbf{H}) = \lambda_{\max}/\lambda_{\min} \gg 1$, fixed-step gradient descent must stay below $2/\lambda_{\max}$, causing painfully slow progress along flat $\lambda_{\min}$ directions.
- **Zero-Probability Catastrophe in KL / MLE:** If $p_{\text{model}}(\mathbf{x}^{(i)}) = 0$ for any training sample, $\ln p_{\text{model}}(\mathbf{x}^{(i)}) = -\infty$. Clamp probabilities away from zero or work in log-space.

---

## 5. Lab & Companion Walkthrough

- **Companion Lab ([ch01_05_math_ml.py](ch01_05_math_ml.py)):** Implements numerically stable `logsumexp`, computes Hessian condition numbers $\kappa(\mathbf{H})$ and optimal directional step sizes $\epsilon^*$, and verifies Moore-Penrose pseudoinverse minimum-norm solutions.
- **Solved Numericals ([02-Solved-Numericals.md](02-Solved-Numericals.md)):** Walks through hand calculations for condition numbers, maximum stable GD step sizes, pseudoinverse projections, and log-sum-exp stabilization.

---

## 6. Summary, Key Takeaways & Navigation

- **Conditioning governs stability:** Both linear system solving ($\kappa(\mathbf{A})$) and gradient descent ($\lambda_{\max}/\lambda_{\min}$) are bottlenecked by extreme singular value/eigenvalue ratios.
- **Work in log-space:** Shifted log-sum-exp eliminates `float32`/`float64` overflow and underflow in softmax and cross-entropy losses.
- **MLE equals minimum KL divergence:** Training with cross-entropy directly minimizes $D_{\text{KL}}(\hat{p}_{\text{data}} \Vert p_{\text{model}})$.
- **Generalization requires inductive bias:** By the No Free Lunch theorem, models generalize only when their capacity and priors match the structure of the data.

← [Module Index](../README.md) | [Next: Ch 6–8 Feedforward, Regularization & Optimization](../Ch06-08-Feedforward-Regularization-and-Optimization/01-Chapter-Notes.md) →
