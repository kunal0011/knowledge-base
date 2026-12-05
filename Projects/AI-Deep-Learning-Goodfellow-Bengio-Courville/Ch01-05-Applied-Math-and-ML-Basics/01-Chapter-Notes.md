# Chapters 1–5: Applied Math, Numerical Computation & ML Basics

## 1. Beginner Intuition
Before building deep neural networks, Goodfellow et al. lay down the three mathematical pillars every practitioner needs:
1. **Linear Algebra (Ch 2):** Data is stored in matrices/tensors, and SVD/eigendecomposition tell us how transformations stretch or collapse space.
2. **Probability & Information Theory (Ch 3):** Models output distributions, and KL divergence / cross-entropy measure how far our model is from the true data distribution.
3. **Numerical Computation (Ch 4) & ML Basics (Ch 5):** Computers use finite-precision floating point! Even mathematically exact formulas can explode or vanish unless we check **condition numbers** and understand **capacity vs. generalization**.

## 2. Core Mathematics

### 2.1 Moore-Penrose Pseudoinverse & Conditioning
For a non-square or singular matrix $\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$:
$$\mathbf{A}^+ = \mathbf{V}\boldsymbol{\Sigma}^+\mathbf{U}^\top,$$
where $\boldsymbol{\Sigma}^+$ takes the reciprocal of every nonzero singular value $\sigma_i > 0$ and transposes.
- **Condition Number:** $\kappa(\mathbf{A}) = \frac{\sigma_{\max}(\mathbf{A})}{\sigma_{\min}(\mathbf{A})}$. Large $\kappa(\mathbf{A})$ means tiny input/rounding errors get amplified by $\kappa(\mathbf{A})$ when solving $\mathbf{A}\mathbf{x} = \mathbf{b}$.

### 2.2 Second-Order Taylor Expansion & Hessian
For scalar $f(\mathbf{x})$ near $\mathbf{x}_0$ with gradient $\mathbf{g} = \nabla_{\mathbf{x}} f(\mathbf{x}_0)$ and Hessian $\mathbf{H}_{ij} = \frac{\partial^2 f}{\partial x_i \partial x_j}$:
$$f(\mathbf{x}_0 - \epsilon \mathbf{g}) \approx f(\mathbf{x}_0) - \epsilon \|\mathbf{g}\|^2 + \frac{1}{2}\epsilon^2 \mathbf{g}^\top \mathbf{H} \mathbf{g}.$$
Optimal step size along $-\mathbf{g}$ is $\epsilon^* = \frac{\mathbf{g}^\top \mathbf{g}}{\mathbf{g}^\top \mathbf{H} \mathbf{g}}$ (when $\mathbf{g}^\top \mathbf{H}\mathbf{g} > 0$).

### 2.3 Capacity, Overfitting, MLE & KL Equivalence
- **No Free Lunch Theorem:** Averaged over *all* possible data-generating distributions, every classification algorithm has the same error rate on unobserved points. We succeed only because real-world distributions have structure (smoothness, hierarchy, locality).
- **MLE minimizes KL Divergence:**
  $$\boldsymbol{\theta}_{\text{MLE}} = \arg\max_{\boldsymbol{\theta}} \sum_{i=1}^m \ln p_{\text{model}}(\mathbf{x}^{(i)}; \boldsymbol{\theta}) = \arg\min_{\boldsymbol{\theta}} D_{\text{KL}}\big(\hat{p}_{\text{data}} \,\|\, p_{\text{model}}\big).$$

---

## 3. Step-by-Step "Trivial" Details Explained
1. **Why does $\epsilon > \frac{2}{\lambda_{\max}(\mathbf{H})}$ cause gradient descent to diverge?**
   Along the eigenvector $\mathbf{v}$ of $\mathbf{H}$ with eigenvalue $\lambda$, a gradient step multiplies the error by $(1 - \epsilon \lambda)$. For convergence we need $|1 - \epsilon \lambda| < 1 \iff 0 < \epsilon \lambda < 2 \iff \epsilon < \frac{2}{\lambda_{\max}}$. If $\lambda_{\max}$ is huge (steep curvature), only tiny learning rates are safe!
2. **Why is minimizing Cross-Entropy identical to minimizing KL divergence?**
   $D_{\text{KL}}(\hat{p}_{\text{data}} \| p_{\text{model}}) = \mathbb{E}_{\hat{p}}[\ln \hat{p}_{\text{data}}(\mathbf{x})] - \mathbb{E}_{\hat{p}}[\ln p_{\text{model}}(\mathbf{x})]$. The first term $-H(\hat{p}_{\text{data}})$ does **not** depend on $\boldsymbol{\theta}$, so its gradient w.r.t. $\boldsymbol{\theta}$ is zero!
3. **Why does log-sum-exp avoid overflow/underflow?**
   Computing $\ln \sum_i e^{z_i}$ directly overflows for $z_i = 1000$. Factoring out $a = \max_i z_i$ gives $a + \ln \sum_i e^{z_i - a}$, where every exponent $z_i - a \le 0$ (so $e^{z_i - a} \in (0, 1]$) and at least one term equals $e^0 = 1$, preventing both overflow and underflow!
