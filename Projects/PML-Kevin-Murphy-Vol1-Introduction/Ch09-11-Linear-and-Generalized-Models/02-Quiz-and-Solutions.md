# Chapters 9–11: Quiz & Detailed Solutions

> **Topic:** LDA/QDA, Logistic Regression Hessian & IRLS, Bayesian Linear Regression  
> **Instructions:** Solve all 4 questions before expanding the solutions.

---

### Question 1
Under what condition does a generative Gaussian classifier $\mathbf{x} \mid (y=c) \sim \mathcal{N}(\boldsymbol{\mu}_c, \Sigma_c)$ produce **linear** decision boundaries (LDA) instead of quadratic boundaries (QDA)?
- (A) When all classes have equal priors $\pi_c = 1/C$
- (B) When all classes **share the same covariance matrix** ($\Sigma_c = \Sigma$ for all $c$)
- (C) When all $\boldsymbol{\mu}_c = \mathbf{0}$
- (D) When $\Sigma_c$ is diagonal

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
When $\Sigma_c = \Sigma$ for all $c$, the quadratic term $-\frac{1}{2}\mathbf{x}^T \Sigma^{-1} \mathbf{x}$ is identical across all classes and cancels in the log-posterior ratio / Softmax, leaving only linear terms $\mathbf{w}_c^T \mathbf{x} + b_c$.

</details>

---

### Question 2
In **Bayesian Linear Regression** with prior $\mathbf{w} \sim \mathcal{N}(\mathbf{0}, \tau^2 I)$ and noise variance $\sigma^2$, the MAP estimate $\mathbf{w}_N$ equals Ridge Regression $(X^T X + \lambda I)^{-1} X^T \mathbf{y}$ with what exact $\lambda$?
- (A) $\lambda = \tau^2 / \sigma^2$
- (B) $\lambda = \sigma^2 / \tau^2$
- (C) $\lambda = \sigma^2 \tau^2$
- (D) $\lambda = 1 / \sigma^2$

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Minimizing $-\log p(\mathbf{y} \mid X, \mathbf{w}) - \log p(\mathbf{w}) = \frac{1}{2\sigma^2}\|X\mathbf{w} - \mathbf{y}\|_2^2 + \frac{1}{2\tau^2}\|\mathbf{w}\|_2^2$, and multiplying by $\sigma^2$, gives $\frac{1}{2}\|X\mathbf{w} - \mathbf{y}\|_2^2 + \frac{\sigma^2}{2\tau^2}\|\mathbf{w}\|_2^2$, so $\lambda = \frac{\sigma^2}{\tau^2}$.

</details>

---

### Question 3 (Numerical)
In 1D Bayesian Linear Regression ($y = w x + \epsilon$, $\epsilon \sim \mathcal{N}(0, 1)$), we have posterior $w \mid \mathcal{D} \sim \mathcal{N}(2.0, 0.25)$. What is the **posterior predictive distribution** $p(y_* \mid x_* = 3, \mathcal{D})$?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **$\mathcal{N}(6.0,\; 3.25)$**

**Step-by-Step Explanation:**
- Predictive mean: $\mu_* = w_N x_* = 2.0 \times 3 = 6.0$.
- Predictive variance: $\sigma_*^2 = \sigma^2 + x_*^2 V_N = 1.0 + 3^2(0.25) = 1.0 + 2.25 = 3.25$.

</details>

---

### Question 4
Why is the **Logistic Regression** NLL Hessian $H(\mathbf{w}) = X^T S X$ (with $S_{ii} = \mu_i(1 - \mu_i)$) always positive semidefinite?
- (A) Because $\mu_i \in (0, 1)$ implies $\mu_i(1 - \mu_i) > 0$, so $\mathbf{v}^T X^T S X \mathbf{v} = \sum_i \mu_i(1-\mu_i)(\mathbf{x}_i^T \mathbf{v})^2 \ge 0$ for all $\mathbf{v}$.
- (B) Because $X$ is always square and symmetric.
- (C) Because $\mu_i$ is linear in $\mathbf{w}$.
- (D) Because $S$ is the identity matrix.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(A)**

**Step-by-Step Explanation:**
Since $S$ has strictly positive diagonal entries $\mu_i(1-\mu_i) > 0$, $X^T S X = (S^{1/2} X)^T (S^{1/2} X) \succeq 0$ everywhere, proving global convexity of binary cross-entropy in linear models.

</details>
