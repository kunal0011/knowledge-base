# Week 09: Weekly Quiz & Detailed Solutions

> **Topic:** Multivariate Gaussians, Conditioning, Affine Transforms & Mahalanobis Distance  
> **Instructions:** Solve all 6 questions before expanding the solutions.

---

### Question 1
Let $\mathbf{x} \sim \mathcal{N}(\boldsymbol{\mu}, \Sigma)$ in $\mathbb{R}^3$ and define $\mathbf{y} = A\mathbf{x} + \mathbf{b}$ where $A \in \mathbb{R}^{2 \times 3}$. What is the distribution of $\mathbf{y}$?
- (A) $\mathcal{N}(A\boldsymbol{\mu} + \mathbf{b},\; A\Sigma)$
- (B) $\mathcal{N}(A\boldsymbol{\mu} + \mathbf{b},\; A\Sigma A^T)$
- (C) $\mathcal{N}(A\boldsymbol{\mu},\; A^T \Sigma A)$
- (D) Not necessarily Gaussian

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Any affine transformation of a Multivariate Gaussian is Gaussian, with mean $\mathbb{E}[A\mathbf{x} + \mathbf{b}] = A\boldsymbol{\mu} + \mathbf{b}$ and covariance $\text{Cov}(A\mathbf{x} + \mathbf{b}) = A \text{Cov}(\mathbf{x}) A^T = A\Sigma A^T$. Notice the shape $(2 \times 3)(3 \times 3)(3 \times 2) = 2 \times 2$!

</details>

---

### Question 2 (Numerical)
Let $\begin{bmatrix} X_1 \\ X_2 \end{bmatrix} \sim \mathcal{N}\left(\begin{bmatrix} 0 \\ 10 \end{bmatrix}, \begin{bmatrix} 9 & 4 \\ 4 & 4 \end{bmatrix}\right)$. Compute the conditional mean $\mu_{1\mid 2}$ and conditional variance $\sigma_{1\mid 2}^2$ given $X_2 = 12$.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **$\mu_{1\mid 2} = 2$, $\sigma_{1\mid 2}^2 = 5$**

**Step-by-Step Explanation:**
1. $\mu_{1\mid 2} = \mu_1 + \Sigma_{12}\Sigma_{22}^{-1}(x_2 - \mu_2) = 0 + 4 \cdot \frac{1}{4}(12 - 10) = 1 \times 2 = 2$.
2. $\sigma_{1\mid 2}^2 = \Sigma_{11} - \Sigma_{12}\Sigma_{22}^{-1}\Sigma_{21} = 9 - 4 \cdot \frac{1}{4} \cdot 4 = 9 - 4 = 5$.

</details>

---

### Question 3 (Numerical)
Compute the squared **Mahalanobis distance** $d_M^2(\mathbf{x}, \boldsymbol{\mu}) = (\mathbf{x} - \boldsymbol{\mu})^T \Sigma^{-1} (\mathbf{x} - \boldsymbol{\mu})$ for $\mathbf{x} = [3, 1]^T$, $\boldsymbol{\mu} = [1, 1]^T$, and $\Sigma = \begin{bmatrix} 2 & 0 \\ 0 & 5 \end{bmatrix}$.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`2`**

**Step-by-Step Explanation:**
$\mathbf{x} - \boldsymbol{\mu} = [2, 0]^T$ and $\Sigma^{-1} = \begin{bmatrix} 1/2 & 0 \\ 0 & 1/5 \end{bmatrix}$:

$$
d_M^2 = \begin{bmatrix} 2 & 0 \end{bmatrix}\begin{bmatrix} 1/2 & 0 \\ 0 & 1/5 \end{bmatrix}\begin{bmatrix} 2 \\ 0 \end{bmatrix} = \frac{2^2}{2} + \frac{0^2}{5} = 2
$$

</details>

---

### Question 4
If $\mathbf{x} \sim \mathcal{N}(\boldsymbol{\mu}, \Sigma)$ is a **jointly** Gaussian vector, what does a zero entry $(\Sigma^{-1})_{ij} = 0$ in the **precision matrix** $\Sigma^{-1}$ signify?
- (A) $X_i$ and $X_j$ are marginally uncorrelated.
- (B) $X_i$ and $X_j$ are **conditionally independent** given all remaining variables $\mathbf{x}_{-\{i,j\}}$.
- (C) $\text{Var}(X_i) = 0$.
- (D) $\Sigma$ is singular.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
In the Gaussian density exponent $-\frac{1}{2}(\mathbf{x}-\boldsymbol{\mu})^T \Lambda (\mathbf{x}-\boldsymbol{\mu})$, the cross-term involving $x_i x_j$ has coefficient $-\Lambda_{ij}$. When $\Lambda_{ij} = 0$, $p(x_i, x_j \mid \mathbf{x}_{-\{i,j\}})$ factors into a product of a function of $x_i$ and a function of $x_j$—the exact definition of conditional independence (the foundation of Gaussian Graphical Models!).

</details>

---

### Question 5
Suppose $X \sim \mathcal{N}(0, 1)$, and let $Y = -X$. Which statement is TRUE?
- (A) Both $X$ and $Y$ are Gaussian, and $(X, Y)$ is jointly Gaussian with invertible covariance $\Sigma \succ 0$.
- (B) Both $X$ and $Y$ are Gaussian, and $\text{Cov}(X, Y) = -1$, so $\Sigma = \begin{bmatrix} 1 & -1 \\ -1 & 1 \end{bmatrix}$ is singular (rank 1).
- (C) $X$ and $Y$ are independent.
- (D) $\text{Var}(X + Y) = 2$.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Since $Y = -X$, $\text{Cov}(X, Y) = -\text{Var}(X) = -1$ and $\text{Var}(Y) = 1$, giving $\Sigma = \begin{bmatrix} 1 & -1 \\ -1 & 1 \end{bmatrix}$ with $\det(\Sigma) = 1 - 1 = 0$ (degenerate Gaussian supported on the line $x + y = 0$). Also $\text{Var}(X + Y) = \text{Var}(0) = 0$.

</details>

---

### Question 6
In a Cholesky-based sampler $\mathbf{x} = \boldsymbol{\mu} + L \boldsymbol{\epsilon}$ where $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, I)$ and $L$ is lower triangular, what matrix equation must $L$ satisfy so that $\mathbf{x} \sim \mathcal{N}(\boldsymbol{\mu}, \Sigma)$?
- (A) $L^T L = \Sigma$
- (B) $L L^T = \Sigma$
- (C) $L^2 = \Sigma$
- (D) $L^{-1} = \Sigma$

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Using the affine transform rule $\text{Cov}(\boldsymbol{\mu} + L\boldsymbol{\epsilon}) = L \text{Cov}(\boldsymbol{\epsilon}) L^T = L I L^T = L L^T$, we require $L L^T = \Sigma$ (the Cholesky factorization of $\Sigma \succ 0$).

</details>
