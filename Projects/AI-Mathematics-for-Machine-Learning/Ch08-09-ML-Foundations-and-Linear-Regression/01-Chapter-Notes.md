# Chapters 8–9: When Models Meet Data & Linear Regression

> **Reference:** Deisenroth, Faisal, Ong — *Mathematics for Machine Learning*, Ch. 8–9  
> **Companion Lab:** [ch08_09_regression.py](ch08_09_regression.py) | **Quiz:** [02-Quiz-and-Solutions.md](02-Quiz-and-Solutions.md)

---

## 1. Chapter 8: The Four Pillars of Machine Learning

Every ML method rests on four mathematical pillars:
1. **Data:** Observations $\{(x_n, y_n)\}_{n=1}^N$ as vectors in an inner product space.
2. **Model:** Function class $f_\theta : \mathbb{R}^D \to \mathbb{R}$ or probability distribution $p(x, y \mid \theta)$.
3. **Objective / Loss:** Empirical Risk Minimization (ERM), Maximum Likelihood (MLE), MAP, or Marginal Likelihood.
4. **Optimization:** Closed-form linear algebra or iterative gradient/second-order methods.

### MLE vs. MAP vs. Full Bayesian Inference
Given dataset $\mathcal{D} = \{x_1, \dots, x_N\}$ i.i.d. from $p(x \mid \theta)$ and prior $p(\theta)$:
- **MLE:** $\hat{\theta}_{\text{MLE}} = \arg\max_\theta \sum_{n=1}^N \log p(x_n \mid \theta)$ (point estimate; prone to overfitting when $N$ is small).
- **MAP:** $\hat{\theta}_{\text{MAP}} = \arg\max_\theta \left( \sum_{n=1}^N \log p(x_n \mid \theta) + \log p(\theta) \right)$ (point estimate with regularizer $-\log p(\theta)$).
- **Full Bayesian Inference:** Computes the entire posterior $p(\theta \mid \mathcal{D}) = \frac{p(\mathcal{D} \mid \theta) p(\theta)}{p(\mathcal{D})}$ and integrates over parameter uncertainty for prediction:

$$
p(x_* \mid \mathcal{D}) = \int p(x_* \mid \theta) \, p(\theta \mid \mathcal{D}) \, d\theta
$$

### Model Selection via Marginal Likelihood (Bayesian Occam's Razor)
For model $\mathcal{M}_k$, the **marginal likelihood (evidence)** is:

$$
p(\mathcal{D} \mid \mathcal{M}_k) = \int p(\mathcal{D} \mid \theta, \mathcal{M}_k) \, p(\theta \mid \mathcal{M}_k) \, d\theta
$$

Because $p(\mathcal{D} \mid \mathcal{M}_k)$ must integrate to $1$ over all datasets $\mathcal{D}$, overly complex models spread probability mass too thinly across too many datasets and are **automatically penalized** without a held-out validation set!

---

## 2. Chapter 9: Linear Regression — Three Equivalent Perspectives

Model: $y_n = \phi(x_n)^\top \theta + \epsilon_n$, with $\epsilon_n \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma^2)$ and design matrix $\Phi \in \mathbb{R}^{N \times K}$ ($\Phi_{nk} = \phi_k(x_n)$).

### Perspective 1: Maximum Likelihood Estimation (MLE)
The negative log-likelihood is:

$$
-\log p(\mathbf{y} \mid \mathbf{X}, \theta) = \frac{N}{2}\log(2\pi\sigma^2) + \frac{1}{2\sigma^2} \|\mathbf{y} - \Phi \theta\|_2^2
$$

Setting $\nabla_\theta \|\mathbf{y} - \Phi\theta\|_2^2 = -2\Phi^\top (\mathbf{y} - \Phi\theta) = 0$ yields the **normal equations**:

$$
\hat{\theta}_{\text{MLE}} = (\Phi^\top \Phi)^{-1} \Phi^\top \mathbf{y}
$$

And the MLE noise variance is $\hat{\sigma}_{\text{MLE}}^2 = \frac{1}{N} \|\mathbf{y} - \Phi \hat{\theta}_{\text{MLE}}\|_2^2$.

### Perspective 2: Geometric Orthogonal Projection (Ch. 3 Connection)
Predicted values $\hat{\mathbf{y}} = \Phi \hat{\theta}_{\text{MLE}} = \Phi (\Phi^\top \Phi)^{-1} \Phi^\top \mathbf{y} = P_{\operatorname{Im}(\Phi)} \mathbf{y}$ are literally the **orthogonal projection** of $\mathbf{y} \in \mathbb{R}^N$ onto the $K$-dimensional column space $\operatorname{Im}(\Phi)$!

### Perspective 3: MAP & Ridge Regression
With isotropic Gaussian prior $\theta \sim \mathcal{N}(0, b^2 I_K)$:

$$
-\log p(\theta \mid \mathbf{X}, \mathbf{y}) = \frac{1}{2\sigma^2} \|\mathbf{y} - \Phi\theta\|_2^2 + \frac{1}{2b^2} \|\theta\|_2^2 + \text{const}
$$

Setting the gradient to zero gives **Ridge Regression** with $\lambda = \frac{\sigma^2}{b^2}$:

$$
\hat{\theta}_{\text{MAP}} = (\Phi^\top \Phi + \lambda I_K)^{-1} \Phi^\top \mathbf{y}
$$

---

## 3. Bayesian Linear Regression (Exact Posterior & Predictive)

Given Gaussian prior $p(\theta) = \mathcal{N}(m_0, S_0)$ and Gaussian likelihood $p(\mathbf{y} \mid \Phi, \theta) = \mathcal{N}(\Phi\theta, \sigma^2 I_N)$:

### Parameter Posterior
$p(\theta \mid \mathbf{X}, \mathbf{y}) = \mathcal{N}(\theta \mid m_N, S_N)$, where:

$$
S_N = \left( S_0^{-1} + \frac{1}{\sigma^2} \Phi^\top \Phi \right)^{-1}, \qquad m_N = S_N \left( S_0^{-1} m_0 + \frac{1}{\sigma^2} \Phi^\top \mathbf{y} \right)
$$

### Posterior Predictive Distribution at $x_*$
Since $y_* = \phi(x_*)^\top \theta + \epsilon_*$ is a linear combination of independent Gaussians:

$$
p(y_* \mid \mathbf{X}, \mathbf{y}, x_*) = \mathcal{N}\!\left( \phi(x_*)^\top m_N, \; \phi(x_*)^\top S_N \phi(x_*) + \sigma^2 \right)
$$

- **Epistemic uncertainty:** $\phi(x_*)^\top S_N \phi(x_*)$ (shrinks as more data arrives near $x_*$).
- **Aleatoric uncertainty:** $\sigma^2$ (irreducible observation noise).

### Worked Numerical 1: 1D Bayesian Linear Regression Update
Suppose $y = \theta x + \epsilon$ with $\epsilon \sim \mathcal{N}(0, 1)$ ($\sigma^2 = 1$), prior $\theta \sim \mathcal{N}(0, 1)$ ($m_0 = 0, S_0 = 1$), and we observe $(x_1, y_1) = (1, 2)$, $(x_2, y_2) = (2, 3)$.
Here $\Phi = \begin{bmatrix} 1 \\ 2 \end{bmatrix}$, $\mathbf{y} = \begin{bmatrix} 2 \\ 3 \end{bmatrix}$.
- $S_N^{-1} = 1^{-1} + 1^{-1} (1^2 + 2^2) = 1 + 5 = 6 \implies S_N = \frac{1}{6}$.
- $m_N = \frac{1}{6} (0 + 1 \cdot (1 \cdot 2 + 2 \cdot 3)) = \frac{8}{6} = \frac{4}{3}$.
- At $x_* = 3$: predictive mean $\mu_* = 3 \cdot \frac{4}{3} = 4$, predictive variance $\sigma_*^2 = 3^2 \cdot \frac{1}{6} + 1 = 1.5 + 1 = 2.5$.

---

## 4. Connections to Production ML & Deep Learning

| Concept | Production ML / DL Application |
| :--- | :--- |
| **$\ell_2$ Weight Decay = Gaussian Prior** | **AdamW / SGD Weight Decay:** Regularizing weights $\|\theta\|_2^2$ corresponds to a zero-mean Gaussian prior $\mathcal{N}(0, b^2 I)$ in MAP estimation. |
| **Epistemic vs. Aleatoric Uncertainty** | **Active Learning, Bayesian Bandits & RL Exploration:** Selecting queries $x_*$ with highest $\phi(x_*)^\top S_N \phi(x_*)$ (LinUCB / Thompson Sampling). |
| **Marginal Likelihood** | **Gaussian Process Hyperparameter Tuning:** Maximizing $\log p(\mathbf{y} \mid \mathbf{X}, \ell, \sigma)$ balances data fit against model complexity automatically. |
| **Bias-Variance Tradeoff** | **Double Descent & Overparameterization:** Classical $K < N$ U-curve vs. modern interpolating regime where implicit norm-minimization (ridgeless limit $\lambda \to 0^+$) generalizes. |
