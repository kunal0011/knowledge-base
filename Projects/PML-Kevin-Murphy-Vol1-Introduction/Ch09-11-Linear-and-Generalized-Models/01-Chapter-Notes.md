# Chapters 9–11: Linear Discriminant Analysis, Logistic Regression, and Bayesian Linear Regression

> **Book:** Kevin P. Murphy, *Probabilistic Machine Learning: An Introduction* (Vol. 1), Part II (Ch. 9–11)  
> **Companion Lab:** [ch09_11_linear_models_pytorch.py](ch09_11_linear_models_pytorch.py)

---

## 1. Key Intuition (Ch. 9–11)

Murphy contrasts two fundamental approaches to classification & regression:
- **Generative Classifiers (Ch. 9 — LDA/QDA/Naive Bayes):** Model $p(\mathbf{x} \mid y=c)$ and $p(y=c)$, then invert via Bayes' rule. When all classes share a covariance matrix $\Sigma$, the quadratic $\mathbf{x}^T \Sigma^{-1} \mathbf{x}$ cancels between classes, yielding a **linear** decision boundary (**LDA**)!
- **Discriminative Classifiers (Ch. 10 — Logistic / Softmax Regression):** Model $p(y \mid \mathbf{x})$ directly without wasting capacity modeling $p(\mathbf{x})$!
- **Bayesian Linear Regression (Ch. 11):** Instead of a single point estimate $\hat{\mathbf{w}}_{\text{Ridge}}$, compute the *full Gaussian posterior* $p(\mathbf{w} \mid \mathcal{D})$ so predictions automatically come with **epistemic uncertainty** that grows far from training data!

---

## 2. Rigorous Mathematical Formulations & Derivations

### 2.1 Generative $\to$ Discriminative Link: Why Gaussian LDA Gives Softmax! (Ch. 9.2)
Suppose class $c \in \{1, \dots, C\}$ has prior $\pi_c$ and Gaussian likelihood $\mathbf{x} \mid (y=c) \sim \mathcal{N}(\boldsymbol{\mu}_c, \Sigma)$ (shared $\Sigma$). By Bayes' rule:
$$\log p(y=c \mid \mathbf{x}) = \log \pi_c - \frac{1}{2}(\mathbf{x} - \boldsymbol{\mu}_c)^T \Sigma^{-1}(\mathbf{x} - \boldsymbol{\mu}_c) + \text{const}$$
Expand the quadratic:
$$-\frac{1}{2}\mathbf{x}^T \Sigma^{-1} \mathbf{x} + \boldsymbol{\mu}_c^T \Sigma^{-1} \mathbf{x} - \frac{1}{2}\boldsymbol{\mu}_c^T \Sigma^{-1} \boldsymbol{\mu}_c$$
Notice $-\frac{1}{2}\mathbf{x}^T \Sigma^{-1} \mathbf{x}$ is **independent of $c$**, so it cancels inside Softmax! Thus:
$$p(y=c \mid \mathbf{x}) = \text{softmax}(\mathbf{w}_c^T \mathbf{x} + b_c), \qquad \mathbf{w}_c = \Sigma^{-1}\boldsymbol{\mu}_c, \quad b_c = -\frac{1}{2}\boldsymbol{\mu}_c^T \Sigma^{-1} \boldsymbol{\mu}_c + \log \pi_c$$
*(If each class has its own $\Sigma_c$, the quadratic term does NOT cancel, giving **QDA**!)*

### 2.2 Logistic Regression: Convexity & IRLS / Newton's Method (Ch. 10.2)
For binary labels $y_i \in \{0, 1\}$ and $\mu_i = \sigma(\mathbf{w}^T \mathbf{x}_i)$, the negative log-likelihood is:
$$\text{NLL}(\mathbf{w}) = -\sum_{i=1}^N \big[y_i \log \mu_i + (1 - y_i)\log(1 - \mu_i)\big]$$
Let's compute its gradient and Hessian:
$$\nabla_{\mathbf{w}} \text{NLL}(\mathbf{w}) = \sum_{i=1}^N (\mu_i - y_i)\mathbf{x}_i = X^T(\boldsymbol{\mu} - \mathbf{y})$$
$$H(\mathbf{w}) = \nabla_{\mathbf{w}}^2 \text{NLL}(\mathbf{w}) = \sum_{i=1}^N \mu_i(1 - \mu_i) \mathbf{x}_i \mathbf{x}_i^T = X^T S X, \qquad S = \text{diag}\big(\mu_i(1 - \mu_i)\big)$$
Since $\mu_i(1 - \mu_i) > 0$, $S \succ 0 \implies H(\mathbf{w}) = X^T S X \succeq 0$ everywhere! Thus Logistic Regression is **globally convex**! Newton's step $\mathbf{w}_{t+1} = \mathbf{w}_t - (X^T S X)^{-1} X^T(\boldsymbol{\mu} - \mathbf{y})$ is **Iteratively Reweighted Least Squares (IRLS)**.

### 2.3 Bayesian Linear Regression & Posterior Predictive (Ch. 11.7)
Prior $\mathbf{w} \sim \mathcal{N}(\mathbf{w}_0, V_0)$, likelihood $\mathbf{y} \mid X, \mathbf{w} \sim \mathcal{N}(X\mathbf{w}, \sigma^2 I_N)$.
By Week 01–03's Linear-Gaussian theorem, the exact posterior is $\mathbf{w} \mid \mathcal{D} \sim \mathcal{N}(\mathbf{w}_N, V_N)$:
$$V_N^{-1} = V_0^{-1} + \frac{1}{\sigma^2} X^T X, \qquad \mathbf{w}_N = V_N\left(V_0^{-1}\mathbf{w}_0 + \frac{1}{\sigma^2} X^T \mathbf{y}\right)$$
*(Special case: $\mathbf{w}_0 = \mathbf{0}, V_0 = \tau^2 I \implies \mathbf{w}_N = (X^T X + \frac{\sigma^2}{\tau^2}I)^{-1} X^T \mathbf{y}$, exact **Ridge Regression** with $\lambda = \sigma^2/\tau^2$!)*
For a new test point $\mathbf{x}_*$, integrating out $\mathbf{w}$ gives the **Posterior Predictive Distribution**:
$$p(y_* \mid \mathbf{x}_*, \mathcal{D}) = \mathcal{N}\Big(\mathbf{w}_N^T \mathbf{x}_*,\;\; \underbrace{\sigma^2}_{\text{aleatoric}} + \underbrace{\mathbf{x}_*^T V_N \mathbf{x}_*}_{\text{epistemic}}\Big)$$

---

## 3. Worked Numericals

### Numerical 1: Bayesian Linear Regression Posterior & Predictive Variance
Let prior $w \sim \mathcal{N}(0, 1)$ ($\tau^2 = 1$), observation noise $\sigma^2 = 0.5$, and 1 data point $(x_1, y_1) = (2, 3)$. Find posterior $p(w \mid \mathcal{D})$ and predictive variance at $x_* = 4$.

**Solution:**
1. $V_N^{-1} = 1 + \frac{2^2}{0.5} = 1 + 8 = 9 \implies V_N = \frac{1}{9}$.
2. $w_N = \frac{1}{9}\left(0 + \frac{2 \times 3}{0.5}\right) = \frac{12}{9} = \frac{4}{3} \approx 1.333$.
3. Predictive variance at $x_* = 4$: $\sigma^2 + x_*^2 V_N = 0.5 + 16 \cdot \frac{1}{9} = 0.5 + 1.778 = 2.278$.

---

## 4. Common Pitfalls & Summary Checklist

- **Pitfall 1 — Separable Data in Unregularized Logistic Regression:** If data is linearly separable, $\|\mathbf{w}\|_2 \to \infty$ as NLL $\to 0$; always add $L_2$ weight decay!
- **Checklist:** [ ] Show LDA reduces to linear Softmax; [ ] Derive Logistic Regression Hessian $X^T S X$; [ ] Run [ch09_11_linear_models_pytorch.py](ch09_11_linear_models_pytorch.py).
