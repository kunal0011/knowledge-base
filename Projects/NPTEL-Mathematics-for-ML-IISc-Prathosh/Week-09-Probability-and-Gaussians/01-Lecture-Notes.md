# Week 09: Probability Axioms, Multivariate Gaussians, Conditioning, and Mahalanobis Distance

> **Course:** Mathematics for Machine Learning (IISc Bengaluru — Prof. A. P. Prathosh NPTEL Style)  
> **Prerequisites:** [Week 03: Spectral Theory & PSD](../Week-03-Spectral-Theory-and-PSD/01-Lecture-Notes.md), [Week 06: Matrix Calculus](../Week-06-Matrix-Calculus-and-MidSem/01-Lecture-Notes.md)  
> **Companion Lab:** [week09_gaussian_pytorch.py](week09_gaussian_pytorch.py)

---

## 1. Intuition & Motivation (101 Story)

Suppose you measure a person's height ($X_1$) and weight ($X_2$). They are strongly correlated: tall people tend to weigh more.
- Now someone asks: *"If I know a person's height is $X_1 = 185\text{ cm}$, what is my updated distribution for their weight $X_2$?"*
- Or in anomaly detection: *"A point is 2 units away from the mean along a high-variance axis vs. 2 units away along a tiny-variance axis. Which one is more surprising?"*

The **Multivariate Gaussian Distribution** $\mathcal{N}(\boldsymbol{\mu}, \Sigma)$ is the undisputed workhorse of probabilistic ML (Gaussian Processes, Kalman Filters, GMMs, VAEs, Diffusion Models) because it is **closed** under affine transformations, marginalization, and conditioning! Moreover, its exponent measures **Mahalanobis distance**—Euclidean distance measured in units of standard deviation along the covariance eigenvectors!

---

## 2. Key Idea & Geometric Interpretation

### 2.1 Mahalanobis Distance & Contours of $\mathcal{N}(\boldsymbol{\mu}, \Sigma)$
The density of $\mathbf{x} \sim \mathcal{N}(\boldsymbol{\mu}, \Sigma)$ ($\Sigma \succ 0$ in $\mathbb{R}^d$) is:

$$
p(\mathbf{x}) = \frac{1}{(2\pi)^{d/2} |\Sigma|^{1/2}} \exp\left(-\frac{1}{2}(\mathbf{x} - \boldsymbol{\mu})^T \Sigma^{-1} (\mathbf{x} - \boldsymbol{\mu})\right)
$$

The quadratic form $d_M(\mathbf{x}, \boldsymbol{\mu}) = \sqrt{(\mathbf{x} - \boldsymbol{\mu})^T \Sigma^{-1} (\mathbf{x} - \boldsymbol{\mu})}$ is the **Mahalanobis distance**.
Factor $\Sigma = Q \Lambda Q^T$ (Week 03). Setting $\mathbf{z} = Q^T(\mathbf{x} - \boldsymbol{\mu})$:

$$
(\mathbf{x} - \boldsymbol{\mu})^T \Sigma^{-1} (\mathbf{x} - \boldsymbol{\mu}) = \mathbf{z}^T \Lambda^{-1} \mathbf{z} = \sum_{i=1}^d \frac{z_i^2}{\lambda_i}
$$

Thus, constant-density contours $d_M^2 = c^2$ are **ellipsoids** centered at $\boldsymbol{\mu}$ whose principal axes align with the eigenvectors $\mathbf{q}_i$ of $\Sigma$, with semi-axis lengths $c\sqrt{\lambda_i}$! Moving 1 unit along a narrow direction ($\lambda_i = 0.01$) incurs $100\times$ larger Mahalanobis penalty than moving 1 unit along a wide direction ($\lambda_i = 1$).

### 2.2 Marginalization & Conditioning (The Gaussian Superpower)
Partition $\mathbf{x} = \begin{bmatrix} \mathbf{x}_1 \\ \mathbf{x}_2 \end{bmatrix} \sim \mathcal{N}\left(\begin{bmatrix} \boldsymbol{\mu}_1 \\ \boldsymbol{\mu}_2 \end{bmatrix}, \begin{bmatrix} \Sigma_{11} & \Sigma_{12} \\ \Sigma_{21} & \Sigma_{22} \end{bmatrix}\right)$:
- **Marginal:** Simply read off the sub-block! $\mathbf{x}_1 \sim \mathcal{N}(\boldsymbol{\mu}_1, \Sigma_{11})$.
- **Conditional ($\mathbf{x}_1 \mid \mathbf{x}_2$):** Also an exact Gaussian, whose covariance is the **Schur complement** $\Sigma_{11} - \Sigma_{12}\Sigma_{22}^{-1}\Sigma_{21}$!

---

## 3. Mathematical Formulation & Complete Derivations

### 3.1 Affine Transformation Property
If $\mathbf{x} \sim \mathcal{N}(\boldsymbol{\mu}, \Sigma)$ and $\mathbf{y} = A\mathbf{x} + \mathbf{b}$:
- $\mathbb{E}[\mathbf{y}] = A\mathbb{E}[\mathbf{x}] + \mathbf{b} = A\boldsymbol{\mu} + \mathbf{b}$.
- $\text{Cov}(\mathbf{y}) = \mathbb{E}[(A\mathbf{x} - A\boldsymbol{\mu})(A\mathbf{x} - A\boldsymbol{\mu})^T] = A \text{Cov}(\mathbf{x}) A^T = A \Sigma A^T$.
Thus $\mathbf{y} \sim \mathcal{N}(A\boldsymbol{\mu} + \mathbf{b},\; A \Sigma A^T)$!
*(Special case: $\mathbf{x} = \boldsymbol{\mu} + L \boldsymbol{\epsilon}$ where $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, I)$ and $\Sigma = L L^T$ via Cholesky factorization!)*

### 3.2 Complete Derivation of Gaussian Conditioning ($\mathbf{x}_1 \mid \mathbf{x}_2$)
Define the precision matrix $\Lambda = \Sigma^{-1} = \begin{bmatrix} \Lambda_{11} & \Lambda_{12} \\ \Lambda_{21} & \Lambda_{22} \end{bmatrix}$.
Fixing $\mathbf{x}_2$ and viewing $\log p(\mathbf{x}_1, \mathbf{x}_2)$ as a quadratic function of $\mathbf{x}_1$ alone:

$$
\begin{aligned}
-\frac{1}{2}(\mathbf{x} - \boldsymbol{\mu})^T \Lambda (\mathbf{x} - \boldsymbol{\mu})
&= -\frac{1}{2}(\mathbf{x}_1 - \boldsymbol{\mu}_1)^T \Lambda_{11} (\mathbf{x}_1 - \boldsymbol{\mu}_1) - (\mathbf{x}_1 - \boldsymbol{\mu}_1)^T \Lambda_{12}(\mathbf{x}_2 - \boldsymbol{\mu}_2) + \text{const}(\mathbf{x}_2)
\end{aligned}
$$

Complete the square in $\mathbf{x}_1$! Comparing with $-\frac{1}{2}(\mathbf{x}_1 - \boldsymbol{\mu}_{1\mid 2})^T \Sigma_{1\mid 2}^{-1}(\mathbf{x}_1 - \boldsymbol{\mu}_{1\mid 2})$:
1. Quadratic term coefficient gives the conditional covariance:

$$
\Sigma_{1\mid 2} = \Lambda_{11}^{-1} = \Sigma_{11} - \Sigma_{12}\Sigma_{22}^{-1}\Sigma_{21}
$$

   (by the block-matrix inverse Schur complement identity!).
2. Linear term coefficient gives $\Sigma_{1\mid 2}^{-1} \boldsymbol{\mu}_{1\mid 2} = \Lambda_{11}\boldsymbol{\mu}_1 - \Lambda_{12}(\mathbf{x}_2 - \boldsymbol{\mu}_2)$, and using $\Lambda_{11}^{-1}\Lambda_{12} = -\Sigma_{12}\Sigma_{22}^{-1}$:

$$
\boldsymbol{\mu}_{1\mid 2} = \boldsymbol{\mu}_1 + \Sigma_{12}\Sigma_{22}^{-1}(\mathbf{x}_2 - \boldsymbol{\mu}_2)
$$

**Key insight:** Conditioning *never increases* uncertainty ($\Sigma_{1\mid 2} \preceq \Sigma_{11}$ because $\Sigma_{12}\Sigma_{22}^{-1}\Sigma_{21} \succeq 0$), and $\Sigma_{1\mid 2}$ does **not** depend on the observed value $\mathbf{x}_2$!

### 3.3 Bayes' Theorem & Uncorrelated vs. Independent
- **Bayes' Rule:** $P(A \mid B) = \frac{P(B \mid A) P(A)}{P(B)}$.
- **Uncorrelated vs. Independent:** Independence ($\implies \text{Cov}(X, Y) = 0$) is strictly stronger than zero correlation in general. **However, for jointly Gaussian variables**, $\Sigma_{12} = 0$ factors the joint density $p(\mathbf{x}_1, \mathbf{x}_2) = p(\mathbf{x}_1)p(\mathbf{x}_2)$—so **uncorrelated $\iff$ independent**!

---

## 4. Research Context & Landmark References

| Reference | Authors / Year | Relevance to ML |
| :--- | :--- | :--- |
| **Pattern Recognition and Machine Learning (Ch. 2)** | Bishop (2006) | Classic block-matrix / Schur complement derivation of Gaussian conditioning. |
| **Gaussian Processes for Machine Learning** | Rasmussen & Williams (2006) | Applies Gaussian conditioning to infinite-dimensional function regression. |

---

## 5. Worked Numericals

### Numerical 1: Conditional Mean & Variance of a Bivariate Gaussian
Let $\begin{bmatrix} X_1 \\ X_2 \end{bmatrix} \sim \mathcal{N}\left(\begin{bmatrix} 2 \\ 4 \end{bmatrix}, \begin{bmatrix} 5 & 3 \\ 3 & 4 \end{bmatrix}\right)$. Find the conditional distribution of $X_1 \mid X_2 = 6$.

**Solution:**
1. Conditional mean:

$$
\mu_{1\mid 2} = \mu_1 + \Sigma_{12}\Sigma_{22}^{-1}(x_2 - \mu_2) = 2 + 3 \cdot \frac{1}{4}(6 - 4) = 2 + 1.5 = 3.5
$$

2. Conditional variance:

$$
\sigma_{1\mid 2}^2 = \Sigma_{11} - \Sigma_{12}\Sigma_{22}^{-1}\Sigma_{21} = 5 - 3 \cdot \frac{1}{4} \cdot 3 = 5 - \frac{9}{4} = 2.75
$$

Thus $X_1 \mid (X_2 = 6) \sim \mathcal{N}(3.5,\; 2.75)$.

### Numerical 2: Mahalanobis Distance
Using $\boldsymbol{\mu} = [0, 0]^T$ and $\Sigma = \begin{bmatrix} 4 & 0 \\ 0 & 1 \end{bmatrix}$, compute the Mahalanobis distance of $\mathbf{x} = [2, 2]^T$ from $\boldsymbol{\mu}$.

**Solution:**

$$
d_M(\mathbf{x}, \boldsymbol{\mu}) = \sqrt{\frac{2^2}{4} + \frac{2^2}{1}} = \sqrt{1 + 4} = \sqrt{5} \approx 2.236
$$

---

### Numerical 3: Affine Transformation of a Multivariate Gaussian

Let $\mathbf{x} \sim \mathcal{N}\left(\begin{bmatrix} 1 \\ 2 \end{bmatrix}, \begin{bmatrix} 4 & 0 \\ 0 & 1 \end{bmatrix}\right)$ and $y = [2, -1]\mathbf{x} + 3$. Find the distribution of $y$.

**Solution:**
- Mean: $\mu_y = 2(1) - 1(2) + 3 = \mathbf{3}$.
- Variance: $\sigma_y^2 = A\Sigma A^T = [2, -1]\begin{bmatrix} 4 & 0 \\ 0 & 1 \end{bmatrix}\begin{bmatrix} 2 \\ -1 \end{bmatrix} = 4(4) + 1(1) = \mathbf{17}$.
Thus $y \sim \mathcal{N}(3, 17)$.

### Numerical 4: Cholesky Sampling Factorization

Find lower-triangular $L$ ($L L^T = \Sigma$) for $\Sigma = \begin{bmatrix} 4 & 2 \\ 2 & 5 \end{bmatrix}$.

**Solution:**
- $L_{11} = \sqrt{4} = 2$.
- $L_{21} = \frac{2}{2} = 1$.
- $L_{22} = \sqrt{5 - 1^2} = \sqrt{4} = 2$.
Thus $L = \begin{bmatrix} 2 & 0 \\ 1 & 2 \end{bmatrix}$ (check: $L L^T = \begin{bmatrix} 4 & 2 \\ 2 & 5 \end{bmatrix}$).

---

## 6. Common Pitfalls & Summary Checklist

- **Pitfall 1 — Marginal Gaussians Don't Imply Joint Gaussian:** If $X \sim \mathcal{N}(0, 1)$ and $Y = S X$ where $S \in \{-1, +1\}$ with prob $1/2$, then $Y \sim \mathcal{N}(0, 1)$ and $\text{Cov}(X, Y) = 0$, yet $(X, Y)$ is *not* jointly Gaussian and $X, Y$ are dependent ($|X| = |Y|$)!
- **Pitfall 2 — Covariance vs. Precision Matrix:** $\Sigma_{ij} = 0$ means $X_i, X_j$ are marginally independent; $(\Sigma^{-1})_{ij} = 0$ means $X_i, X_j$ are **conditionally independent** given all other variables!

**Checklist:**
- [ ] Derive $\boldsymbol{\mu}_{1\mid 2}$ and $\Sigma_{1\mid 2}$ by completing the square on the precision matrix.
- [ ] Relate Mahalanobis distance to the eigenvalues/eigenvectors of $\Sigma$.
- [ ] Run [week09_gaussian_pytorch.py](week09_gaussian_pytorch.py) to verify Cholesky sampling, Mahalanobis distance, and Gaussian conditioning.
