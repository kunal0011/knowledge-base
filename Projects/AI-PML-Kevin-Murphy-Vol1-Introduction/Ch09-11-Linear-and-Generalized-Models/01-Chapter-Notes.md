# Chapters 9–11: Linear Discriminant Analysis, Logistic Regression, and Linear/Bayesian Linear Regression

> **Book:** Kevin P. Murphy, *Probabilistic Machine Learning: An Introduction* (Vol. 1, MIT Press, 2022), Part II (Ch. 9–11)  
> **Companion Lab:** [ch09_11_linear_models_pytorch.py](ch09_11_linear_models_pytorch.py)

---

## 1. Intuition & Engineering Motivation (Chapters 9–11)

Part II's second half systematically builds every classical linear model for classification and regression, highlighting the deep duality between **generative** and **discriminative** modeling:
1. **Linear Discriminant Analysis (Ch. 9):** Models class-conditional densities $p(\mathbf{x} \mid y=c) = \mathcal{N}(\boldsymbol{\mu}_c, \Sigma_c)$ and class priors $\pi_c$. When covariances are tied ($\Sigma_c = \Sigma$), the posterior $p(y=c \mid \mathbf{x})$ algebraically collapses to **Softmax**!
2. **Logistic & Multinomial Regression (Ch. 10):** Discards $p(\mathbf{x})$ entirely and models $p(y \mid \mathbf{x})$ directly via convex NLL minimization (**IRLS / Newton's Method**).
3. **Linear & Bayesian Linear Regression (Ch. 11):** Connects **Ordinary Least Squares**, **Ridge ($L_2$)**, **Lasso ($L_1$)**, and **Full Bayesian Posterior $p(\mathbf{w} \mid \mathcal{D})$**, showing how predictive variance automatically grows in out-of-distribution regions!

---

## 2. Generative Classifiers: GDA, LDA, QDA & Naive Bayes (Chapter 9)

### 2.1 Gaussian Discriminant Analysis (GDA): QDA vs. LDA
Assume class priors $p(y=c) = \pi_c$ and $\mathbf{x} \mid (y=c) \sim \mathcal{N}(\boldsymbol{\mu}_c, \Sigma_c)$. By Bayes' rule:

$$
\log p(y=c \mid \mathbf{x}) = \log \pi_c - \frac{1}{2}\log |\Sigma_c| - \frac{1}{2}(\mathbf{x} - \boldsymbol{\mu}_c)^T \Sigma_c^{-1}(\mathbf{x} - \boldsymbol{\mu}_c) + \text{const}
$$

- **QDA (Quadratic Discriminant Analysis):** Each class has its own $\Sigma_c$, keeping the quadratic $\mathbf{x}^T \Sigma_c^{-1} \mathbf{x}$ term and producing curved (ellipsoidal/parabolic) boundaries. Parameters: $O(C D^2)$ (can overfit when $D$ is large!).
- **LDA (Linear Discriminant Analysis, tied $\Sigma_c = \Sigma$):** Expand the quadratic:

$$
-\frac{1}{2}(\mathbf{x} - \boldsymbol{\mu}_c)^T \Sigma^{-1}(\mathbf{x} - \boldsymbol{\mu}_c) = -\frac{1}{2}\mathbf{x}^T \Sigma^{-1}\mathbf{x} + \boldsymbol{\mu}_c^T \Sigma^{-1}\mathbf{x} - \frac{1}{2}\boldsymbol{\mu}_c^T \Sigma^{-1}\boldsymbol{\mu}_c
$$

Because $-\frac{1}{2}\mathbf{x}^T \Sigma^{-1}\mathbf{x}$ does **not** depend on $c$, it cancels in the Softmax normalizer! Thus:

$$
p(y = c \mid \mathbf{x}) = \text{softmax}\big(\mathbf{w}_c^T \mathbf{x} + b_c\big), \qquad \mathbf{w}_c = \Sigma^{-1}\boldsymbol{\mu}_c, \quad b_c = -\frac{1}{2}\boldsymbol{\mu}_c^T \Sigma^{-1}\boldsymbol{\mu}_c + \log \pi_c
$$

- **Naive Bayes (Ch. 9.3):** Further assumes conditional independence given $y$: $p(\mathbf{x} \mid y=c) = \prod_{d=1}^D p(x_d \mid y=c)$ (diagonal $\Sigma_c$), reducing parameters to $O(C D)$!

---

## 3. Logistic & Softmax Regression (Chapter 10)

### 3.1 Binary Logistic Regression: Gradient, Hessian & IRLS
Let $\mu_i = \sigma(\mathbf{w}^T \mathbf{x}_i) \in (0, 1)$ for $y_i \in \{0, 1\}$. The $L_2$-regularized negative log-likelihood is:

$$
J(\mathbf{w}) = -\sum_{i=1}^N \big[y_i \ln \mu_i + (1 - y_i)\ln(1 - \mu_i)\big] + \frac{\lambda}{2}\|\mathbf{w}\|_2^2
$$

Differentiating once (using $\sigma'(z) = \sigma(z)(1-\sigma(z)) = \mu(1-\mu)$):

$$
\nabla_{\mathbf{w}} J(\mathbf{w}) = \sum_{i=1}^N (\mu_i - y_i)\mathbf{x}_i + \lambda \mathbf{w} = X^T(\boldsymbol{\mu} - \mathbf{y}) + \lambda \mathbf{w}
$$

Differentiating a second time:

$$
H(\mathbf{w}) = \nabla_{\mathbf{w}}^2 J(\mathbf{w}) = \sum_{i=1}^N \mu_i(1 - \mu_i)\mathbf{x}_i \mathbf{x}_i^T + \lambda I = X^T S X + \lambda I, \qquad S = \text{diag}\big(\mu_i(1 - \mu_i)\big)
$$

Since $\mu_i(1-\mu_i) > 0$, $S \succ 0 \implies X^T S X \succeq 0$ everywhere—proving **global convexity**!
**IRLS (Iteratively Reweighted Least Squares):** Newton's update $\mathbf{w}_{t+1} = \mathbf{w}_t - H^{-1}\nabla J$ can be rewritten as solving a weighted Ridge problem at every iteration!

### 3.2 Generative (LDA) vs. Discriminative (Logistic Regression)
- **Asymptotic Error ($N \to \infty$):** If the Gaussian assumption is **wrong**, Logistic Regression achieves strictly lower asymptotic error because it makes no assumption about $p(\mathbf{x})$.
- **Small-$N$ Sample Efficiency:** If the Gaussian assumption is **roughly true**, LDA converges in $O(\log D)$ samples vs. $O(D)$ for Logistic Regression (Ng & Jordan, 2002)!

---

## 4. Linear Regression, Regularization & Bayesian Linear Regression (Chapter 11)

### 4.1 Exact Bayesian Linear Regression Posterior (Ch. 11.7)
Given prior $\mathbf{w} \sim \mathcal{N}(\mathbf{w}_0, V_0)$ and likelihood $\mathbf{y} \mid X, \mathbf{w} \sim \mathcal{N}(X\mathbf{w}, \sigma^2 I_N)$, applying Ch. 3's Linear-Gaussian theorem gives $\mathbf{w} \mid \mathcal{D} \sim \mathcal{N}(\mathbf{w}_N, V_N)$:

$$
V_N^{-1} = V_0^{-1} + \frac{1}{\sigma^2} X^T X, \qquad \mathbf{w}_N = V_N \left(V_0^{-1}\mathbf{w}_0 + \frac{1}{\sigma^2} X^T \mathbf{y}\right)
$$

**Connection to Ridge:** Setting $\mathbf{w}_0 = \mathbf{0}$ and $V_0 = \tau^2 I_D$ gives $\mathbf{w}_N = \big(X^T X + \frac{\sigma^2}{\tau^2} I_D\big)^{-1} X^T \mathbf{y}$—exact **Ridge Regression** with $\lambda = \sigma^2 / \tau^2$!

### 4.2 Posterior Predictive Distribution (Epistemic + Aleatoric Uncertainty)
For a new query $\mathbf{x}_*$, $y_* = \mathbf{w}^T \mathbf{x}_* + \epsilon_*$ ($\epsilon_* \sim \mathcal{N}(0, \sigma^2)$). Because $\mathbf{w} \mid \mathcal{D} \sim \mathcal{N}(\mathbf{w}_N, V_N)$ and $\epsilon_*$ are independent Gaussians:

$$
p(y_* \mid \mathbf{x}_*, \mathcal{D}) = \mathcal{N}\Big(\mathbf{w}_N^T \mathbf{x}_*,\;\; \underbrace{\sigma^2}_{\text{aleatoric noise}} + \underbrace{\mathbf{x}_*^T V_N \mathbf{x}_*}_{\text{epistemic uncertainty}}\Big)
$$

As $\mathbf{x}_*$ moves far away from the training cluster, $\mathbf{x}_*^T V_N \mathbf{x}_*$ grows quadratically, naturally signaling **"I don't know!"**

### 4.3 Evidence Approximation (Empirical Bayes, Ch. 11.7.4)
The log marginal likelihood $\log p(\mathbf{y} \mid X, \alpha, \beta)$ (where $\alpha = 1/\tau^2$, $\beta = 1/\sigma^2$) automatically tunes $(\alpha, \beta)$ without a validation set, balancing data fit against Occam's razor complexity $-\frac{1}{2}\log |\alpha I + \beta X^T X|$.

---

## 5. Worked Numericals

### Numerical 1: 1D Bayesian Linear Regression Posterior & Predictive
Prior $w \sim \mathcal{N}(0, 2)$ ($\tau^2 = 2$), noise $\sigma^2 = 1$, and two observations $(x_1, y_1) = (1, 2)$, $(x_2, y_2) = (2, 4)$. Find $p(w \mid \mathcal{D})$ and $p(y_* \mid x_* = 3, \mathcal{D})$.

**Solution:**
1. $X^T X = 1^2 + 2^2 = 5$, $X^T \mathbf{y} = 1(2) + 2(4) = 10$.
2. Posterior precision: $V_N^{-1} = \frac{1}{2} + \frac{5}{1} = 5.5 = \frac{11}{2} \implies V_N = \frac{2}{11} \approx 0.1818$.
3. Posterior mean: $w_N = \frac{2}{11}(0 + 10) = \frac{20}{11} \approx 1.8182$.
4. Predictive at $x_* = 3$:
   - Mean: $3 \times \frac{20}{11} = \frac{60}{11} \approx \mathbf{5.4545}$.
   - Variance: $\sigma^2 + x_*^2 V_N = 1 + 9 \cdot \frac{2}{11} = \frac{29}{11} \approx \mathbf{2.6364}$.

---

## 6. Common Pitfalls & Summary Checklist

- **Pitfall 1 — Separable Data in Logistic Regression:** With $\lambda = 0$ on linearly separable data, MLE drives $\|\mathbf{w}\|_2 \to \infty$ (step-function logits); always regularize!
- **Pitfall 2 — Prior-to-Likelihood Scale in Ridge:** Ridge penalty $\lambda$ corresponds to noise-to-prior variance ratio $\sigma^2 / \tau^2$, *not* $\tau^2 / \sigma^2$.

**Checklist:**
- [ ] Derive LDA $\to$ Softmax weights $\mathbf{w}_c = \Sigma^{-1}\boldsymbol{\mu}_c$ and $b_c$.
- [ ] Prove Logistic Regression convexity via $H(\mathbf{w}) = X^T S X \succeq 0$.
- [ ] Run [ch09_11_linear_models_pytorch.py](ch09_11_linear_models_pytorch.py) to verify Bayesian LR and IRLS Hessian PSD.
