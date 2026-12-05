# Module 01: Quiz & Detailed Solutions

> **Topic:** Mean-Field VI, CAVI, BBVI & Laplace Approximation  
> **Instructions:** Solve all 4 questions before expanding the solutions.

---

### Question 1
In **Mean-Field Variational Inference** $q(\mathbf{z}) = \prod_{j=1}^M q_j(z_j)$ applied to a correlated multivariate Gaussian posterior $\mathcal{N}(\boldsymbol{\mu}, \Sigma)$, what does each optimal factor $q_j^*(z_j)$ capture?
- (A) The true marginal variance $\Sigma_{jj}$ (overestimating uncertainty)
- (B) The conditional variance $(\Sigma^{-1})_{jj}^{-1}$, which **underestimates** the true marginal variance whenever variables are correlated
- (C) Always variance $1.0$
- (D) The mode of the prior

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Because Mean-Field VI minimizes Reverse KL $D_{\text{KL}}(q \| p)$, $q_j^*(z_j)$ has variance $(\Lambda_{jj})^{-1} \le \Sigma_{jj}$ (with strict inequality whenever off-diagonal precision entries $\Lambda_{j, -j} \neq 0$).

</details>

---

### Question 2 (Numerical)
A 2D Gaussian posterior has covariance $\Sigma = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$. What variance does Mean-Field VI $q(z_1)q(z_2)$ assign to $z_1$, compared to the true marginal variance $\Sigma_{11} = 2$?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`1.5`** (vs. true variance `2.0`)

**Step-by-Step Explanation:**
$\det(\Sigma) = 4 - 1 = 3$, so $\Lambda = \Sigma^{-1} = \frac{1}{3}\begin{bmatrix} 2 & -1 \\ -1 & 2 \end{bmatrix}$.
Mean-Field variance is $\Lambda_{11}^{-1} = \frac{3}{2} = 1.5 < 2.0$.

</details>

---

### Question 3
Which Black-Box VI gradient estimator has **lower variance** for continuous latent variables $\mathbf{z} \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\sigma}^2)$?
- (A) Score-Function (REINFORCE) estimator
- (B) Pathwise (Reparameterization) estimator $\mathbf{z} = \boldsymbol{\mu} + \boldsymbol{\sigma} \odot \boldsymbol{\epsilon}$
- (C) Finite differences
- (D) Laplace approximation

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
The pathwise estimator leverages $\nabla_{\mathbf{z}} f(\mathbf{z})$ directly (first-order information about the integrand), yielding dramatically lower variance than REINFORCE (which treats $f(\mathbf{z})$ as a black-box scalar reward).

</details>

---

### Question 4 (Numerical)
Using the **Laplace Approximation** for a 1D log-posterior $\log p(\theta \mid \mathcal{D}) = -2(\theta - 3)^2 - \frac{1}{2}\theta^2 + \text{const}$, find the Gaussian approximation $\mathcal{N}(\hat{\theta}_{\text{MAP}}, \sigma^2)$.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **$\mathcal{N}(2.4,\; 0.2)$**

**Step-by-Step Explanation:**
1. First derivative: $\frac{d}{d\theta}\log p = -4(\theta - 3) - \theta = -5\theta + 12 = 0 \implies \hat{\theta}_{\text{MAP}} = \frac{12}{5} = 2.4$.
2. Negative second derivative (precision): $H = -\frac{d^2}{d\theta^2}\log p = 5 \implies \sigma^2 = H^{-1} = \frac{1}{5} = 0.2$.

</details>
