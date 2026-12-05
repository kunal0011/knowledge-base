# Chapters 8–9: Quiz and Full Solutions

---

## Questions

1. **MLE vs. MAP Equivalence:** Show that MAP estimation with a Laplace prior $p(\theta) \propto \exp(-\frac{1}{b}\|\theta\|_1)$ is equivalent to **Lasso ($\ell_1$-regularized) regression**.
2. **Normal Equations & Rank Deficiency:** What happens to $(\Phi^\top \Phi)^{-1} \Phi^\top \mathbf{y}$ when $K > N$ (more features than samples)? How does Ridge regularization $\lambda > 0$ fix this?
3. **Bias of MLE Variance Estimator:** In linear regression $y = \Phi \theta + \epsilon$ ($\epsilon \sim \mathcal{N}(0, \sigma^2 I_N)$, $\operatorname{rank}(\Phi) = K$), prove that $\mathbb{E}[\|\mathbf{y} - \Phi \hat{\theta}_{\text{MLE}}\|_2^2] = (N - K)\sigma^2$, so $\hat{\sigma}_{\text{MLE}}^2$ underestimates $\sigma^2$ by factor $\frac{N-K}{N}$.
4. **Bayesian Linear Regression Update:** Starting from prior $\theta \sim \mathcal{N}(0, 2 I_2)$ and noise $\sigma^2 = 1$, observe $\Phi = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}$, $\mathbf{y} = \begin{bmatrix} 3 \\ -1 \end{bmatrix}$. Compute $S_N$ and $m_N$.
5. **Dual / Kernelized Ridge Regression (Woodbury):** Using the matrix identity $(\Phi^\top \Phi + \lambda I_K)^{-1} \Phi^\top = \Phi^\top (\Phi \Phi^\top + \lambda I_N)^{-1}$, explain when the dual form is faster than the primal form.
6. **Marginal Likelihood Formula:** Write the exact distribution of $\mathbf{y}$ after integrating out $\theta \sim \mathcal{N}(0, S_0)$ in $\mathbf{y} = \Phi\theta + \epsilon$ ($\epsilon \sim \mathcal{N}(0, \sigma^2 I_N)$).

---

## Full Solutions

### 1. MLE vs. MAP Equivalence (Lasso)
With Gaussian likelihood $p(\mathbf{y} \mid \Phi, \theta) = \mathcal{N}(\Phi\theta, \sigma^2 I_N)$ and Laplace prior $p(\theta) = \prod_{k=1}^K \frac{1}{2b} e^{-|\theta_k|/b}$:

$$
-\log p(\theta \mid \mathbf{X}, \mathbf{y}) = \frac{1}{2\sigma^2} \|\mathbf{y} - \Phi\theta\|_2^2 + \frac{1}{b} \|\theta\|_1 + \text{const}
$$

Multiplying by $2\sigma^2$ gives $\min_\theta \|\mathbf{y} - \Phi\theta\|_2^2 + \frac{2\sigma^2}{b} \|\theta\|_1$, which is Lasso with $\lambda = \frac{2\sigma^2}{b}$.

### 2. Normal Equations & Rank Deficiency
When $K > N$, $\operatorname{rank}(\Phi^\top \Phi) = \operatorname{rank}(\Phi) \le N < K$, so $\Phi^\top \Phi \in \mathbb{R}^{K \times K}$ is singular and non-invertible (infinitely many interpolating $\theta$ exist).
Adding $\lambda I_K$ ($\lambda > 0$) shifts every eigenvalue $\mu_i \ge 0$ to $\mu_i + \lambda \ge \lambda > 0$, making $\Phi^\top \Phi + \lambda I_K \succ 0$ strictly positive definite and uniquely invertible.

### 3. Bias of MLE Variance Estimator
Let $P = \Phi(\Phi^\top \Phi)^{-1}\Phi^\top$ be the rank-$K$ orthogonal projection onto $\operatorname{Im}(\Phi)$. The residual is:

$$
\mathbf{r} = \mathbf{y} - \Phi\hat{\theta}_{\text{MLE}} = (I_N - P)\mathbf{y} = (I_N - P)(\Phi\theta + \epsilon) = (I_N - P)\epsilon
$$

Since $(I_N - P)$ is symmetric and idempotent with $\operatorname{tr}(I_N - P) = N - K$:

$$
\mathbb{E}[\|\mathbf{r}\|_2^2] = \mathbb{E}[\epsilon^\top (I_N - P) \epsilon] = \operatorname{tr}\big((I_N - P) \mathbb{E}[\epsilon\epsilon^\top]\big) = \sigma^2 \operatorname{tr}(I_N - P) = (N - K)\sigma^2
$$

Thus $\mathbb{E}[\hat{\sigma}_{\text{MLE}}^2] = \frac{N - K}{N} \sigma^2$ (hence dividing by $N - K$ gives the unbiased estimator).

### 4. Bayesian Linear Regression Update
Here $S_0^{-1} = \frac{1}{2} I_2$ and $\Phi^\top \Phi = I_2$:
- $S_N^{-1} = \frac{1}{2} I_2 + 1 \cdot I_2 = \frac{3}{2} I_2 \implies S_N = \frac{2}{3} I_2$.
- $m_N = \frac{2}{3} I_2 (0 + I_2 \mathbf{y}) = \begin{bmatrix} 2 \\ -2/3 \end{bmatrix}$.

### 5. Dual / Kernelized Ridge Regression
- **Primal:** $(\Phi^\top \Phi + \lambda I_K)^{-1} \Phi^\top \mathbf{y}$ inverts a $K \times K$ matrix in $O(K^3)$.
- **Dual:** $\Phi^\top (\Phi \Phi^\top + \lambda I_N)^{-1} \mathbf{y}$ inverts an $N \times N$ Gram matrix $K = \Phi\Phi^\top$ in $O(N^3)$.
The dual form is faster whenever **$N \ll K$** (high-dimensional features or infinite-dimensional RKHS kernels!).

### 6. Marginal Likelihood Formula
Since $\mathbf{y} = \Phi\theta + \epsilon$ is a sum of independent Gaussians:
- $\mathbb{E}[\mathbf{y}] = \Phi \mathbb{E}[\theta] + \mathbb{E}[\epsilon] = 0$
- $\operatorname{Cov}[\mathbf{y}] = \Phi S_0 \Phi^\top + \sigma^2 I_N$

Therefore:

$$
p(\mathbf{y} \mid \mathbf{X}) = \mathcal{N}\!\left( \mathbf{y} \mid 0, \; \Phi S_0 \Phi^\top + \sigma^2 I_N \right)
$$
