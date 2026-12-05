# Week 03: Spectral Theorem, Positive Semidefinite (PSD) Matrices, and PCA

> **Course:** Mathematics for Machine Learning (IISc Bengaluru — Prof. A. P. Prathosh NPTEL Style)  
> **Prerequisites:** [Week 02: Norms & Projections](../Week-02-Norms-Projections-and-OLS/01-Lecture-Notes.md)  
> **Companion Lab:** [week03_spectral_pytorch.py](week03_spectral_pytorch.py)

---

## 1. Intuition & Motivation (101 Story)

When a matrix $A$ multiplies a vector $\mathbf{x}$, it usually **rotates and stretches** $\mathbf{x}$ into a completely different direction.
**Eigenvectors** are the rare, special directions that $A$ does **not rotate at all**—it only stretches (or flips) them by a scalar factor $\lambda$: $A\mathbf{v} = \lambda \mathbf{v}$!

In Machine Learning, symmetric matrices appear *everywhere*:
- **Covariance matrices** $\Sigma = \frac{1}{N} X^T X$
- **Hessian matrices** $H = \nabla^2 f(\mathbf{w})$
- **Kernel (Gram) matrices** $K_{ij} = k(\mathbf{x}_i, \mathbf{x}_j)$
- **Graph Laplacians** $L = D - W$

Why are **symmetric** matrices so magical? Because the **Spectral Theorem** guarantees that *every* real symmetric matrix has **real eigenvalues** and a complete set of **mutually orthogonal eigenvectors**! Visually, a symmetric matrix is nothing more than: **Rotate $\to$ Stretch along perpendicular axes $\to$ Rotate back!** That exact picture gives us **Principal Component Analysis (PCA)** and **Convexity via Positive Semidefiniteness (PSD)**.

---

## 2. Key Idea & Geometric Interpretation

### 2.1 Spectral Decomposition ($A = Q \Lambda Q^T$)
For any real symmetric matrix $A = A^T \in \mathbb{R}^{n \times n}$, there exists an orthogonal matrix $Q$ ($Q^T Q = Q Q^T = I$) and real diagonal matrix $\Lambda = \text{diag}(\lambda_1, \dots, \lambda_n)$ such that:

$$
A = Q \Lambda Q^T = \sum_{i=1}^n \lambda_i \mathbf{q}_i \mathbf{q}_i^T
$$

Each rank-1 matrix $\mathbf{q}_i \mathbf{q}_i^T$ is an orthogonal projector onto the $i$-th eigen-axis!

### 2.2 Rayleigh Quotient & Geometry of PSD Matrices
The quadratic form $\mathbf{x}^T A \mathbf{x}$ describes a bowl, saddle, or inverted bowl:
- **Positive Definite ($A \succ 0$):** All $\lambda_i > 0 \iff \mathbf{x}^T A \mathbf{x} > 0\;\forall \mathbf{x} \neq \mathbf{0}$ (strictly convex upward bowl; level sets $\mathbf{x}^T A \mathbf{x} = c$ are **ellipsoids** with semi-axes proportional to $1/\sqrt{\lambda_i}$!).
- **Positive Semidefinite ($A \succeq 0$):** All $\lambda_i \ge 0 \iff \mathbf{x}^T A \mathbf{x} \ge 0\;\forall \mathbf{x}$.
- **Indefinite:** Mixed positive and negative $\lambda_i$ (a **saddle**!).

---

## 3. Mathematical Formulation & Complete Derivations

### 3.1 Proof of the Two Core Spectral Properties (Real Eigenvalues & Orthogonal Eigenvectors)
Let $A = A^T \in \mathbb{R}^{n \times n}$.
1. **All eigenvalues $\lambda$ are real:** Suppose $A\mathbf{v} = \lambda\mathbf{v}$ with $\mathbf{v} \in \mathbb{C}^n \setminus \{\mathbf{0}\}$. Take the conjugate transpose $\mathbf{v}^* A \mathbf{v}$:

$$
\mathbf{v}^* A \mathbf{v} = \lambda (\mathbf{v}^* \mathbf{v}) = \lambda \|\mathbf{v}\|_2^2
$$

   Take the complex conjugate transpose of the scalar $\mathbf{v}^* A \mathbf{v}$ (using $A^* = A^T = A$):

$$
(\mathbf{v}^* A \mathbf{v})^* = \mathbf{v}^* A^* \mathbf{v} = \mathbf{v}^* A \mathbf{v} \implies \bar{\lambda}\|\mathbf{v}\|_2^2 = \lambda \|\mathbf{v}\|_2^2 \implies \bar{\lambda} = \lambda \in \mathbb{R}
$$

2. **Eigenvectors of distinct eigenvalues are orthogonal:** Suppose $A\mathbf{v}_1 = \lambda_1 \mathbf{v}_1$ and $A\mathbf{v}_2 = \lambda_2 \mathbf{v}_2$ with $\lambda_1 \neq \lambda_2$:

$$
\lambda_1 (\mathbf{v}_1^T \mathbf{v}_2) = (A\mathbf{v}_1)^T \mathbf{v}_2 = \mathbf{v}_1^T A^T \mathbf{v}_2 = \mathbf{v}_1^T A \mathbf{v}_2 = \lambda_2 (\mathbf{v}_1^T \mathbf{v}_2)
$$

   Thus $(\lambda_1 - \lambda_2)(\mathbf{v}_1^T \mathbf{v}_2) = 0$. Since $\lambda_1 \neq \lambda_2$, we must have $\mathbf{v}_1^T \mathbf{v}_2 = 0$!

### 3.2 Rayleigh Quotient & Courant-Fischer Min-Max Theorem
For symmetric $A$, define the **Rayleigh Quotient** for $\mathbf{x} \neq \mathbf{0}$:

$$
R_A(\mathbf{x}) = \frac{\mathbf{x}^T A \mathbf{x}}{\mathbf{x}^T \mathbf{x}}
$$

Write $\mathbf{x} = Q\mathbf{c}$ in the orthonormal eigenbasis ($\|\mathbf{x}\|_2^2 = \|\mathbf{c}\|_2^2 = \sum_i c_i^2$):

$$
R_A(\mathbf{x}) = \frac{\mathbf{c}^T (Q^T A Q) \mathbf{c}}{\mathbf{c}^T \mathbf{c}} = \frac{\sum_{i=1}^n \lambda_i c_i^2}{\sum_{i=1}^n c_i^2}
$$

Since $\lambda_{\min} \le \lambda_i \le \lambda_{\max}$ and $c_i^2 \ge 0$, $R_A(\mathbf{x})$ is a weighted average of eigenvalues:

$$
\lambda_{\min} \le \frac{\mathbf{x}^T A \mathbf{x}}{\mathbf{x}^T \mathbf{x}} \le \lambda_{\max}
$$

with equality at $\mathbf{q}_{\min}$ and $\mathbf{q}_{\max}$!

### 3.3 Derivation of PCA (Maximum Variance Formulation)
Let $\{\mathbf{x}_i\}_{i=1}^N \subset \mathbb{R}^d$ be centered ($\bar{\mathbf{x}} = \mathbf{0}$) with sample covariance $\Sigma = \frac{1}{N} \sum_{i=1}^N \mathbf{x}_i \mathbf{x}_i^T \succeq 0$.
We seek a unit direction $\mathbf{u} \in \mathbb{R}^d$ ($\|\mathbf{u}\|_2 = 1$) maximizing the variance of the projected data $z_i = \mathbf{u}^T \mathbf{x}_i$:

$$
\max_{\|\mathbf{u}\|_2 = 1} \; \frac{1}{N}\sum_{i=1}^N (\mathbf{u}^T \mathbf{x}_i)^2 = \mathbf{u}^T \left(\frac{1}{N}\sum_{i=1}^N \mathbf{x}_i \mathbf{x}_i^T\right) \mathbf{u} = \mathbf{u}^T \Sigma \mathbf{u}
$$

Using a Lagrange multiplier $\lambda$ for $\mathbf{u}^T \mathbf{u} = 1$:

$$
\mathcal{L}(\mathbf{u}, \lambda) = \mathbf{u}^T \Sigma \mathbf{u} - \lambda(\mathbf{u}^T \mathbf{u} - 1) \implies \nabla_{\mathbf{u}} \mathcal{L} = 2\Sigma \mathbf{u} - 2\lambda \mathbf{u} = \mathbf{0} \implies \Sigma \mathbf{u} = \lambda \mathbf{u}
$$

Thus $\mathbf{u}$ must be an eigenvector of $\Sigma$, and the projected variance is $\mathbf{u}^T \Sigma \mathbf{u} = \lambda$! Maximizing variance selects the **top eigenvector** $\mathbf{q}_1$ with eigenvalue $\lambda_1$, and iteratively constraining $\mathbf{u}_k \perp \mathbf{u}_1, \dots, \mathbf{u}_{k-1}$ selects the top-$k$ eigenvectors of $\Sigma$.

---

## 4. Research Context & Landmark References

| Reference | Authors / Year | Relevance to ML |
| :--- | :--- | :--- |
| **On Lines and Planes of Closest Fit** | Karl Pearson (1901) | Invented PCA as minimum-reconstruction-error subspace fitting. |
| **Analysis of a Complex of Statistical Variables** | Harold Hotelling (1933) | Derived PCA via maximum variance & covariance eigenvectors. |

---

## 5. Worked Numericals

### Numerical 1: Eigenvalues, Trace, Determinant & PSD Check
Let $A = \begin{bmatrix} 5 & 2 \\ 2 & 2 \end{bmatrix}$. Find its eigenvalues, verify $\text{tr}(A)$ and $\det(A)$, and determine if $A \succ 0$.

**Solution:**
1. Characteristic polynomial: $\det(A - \lambda I) = (5 - \lambda)(2 - \lambda) - 4 = \lambda^2 - 7\lambda + 6 = (\lambda - 6)(\lambda - 1) = 0$.
   Eigenvalues: $\lambda_1 = 6$, $\lambda_2 = 1$.
2. Check: $\text{tr}(A) = 5 + 2 = 7 = 6 + 1$; $\det(A) = 10 - 4 = 6 = 6 \times 1$.
3. Since $\lambda_1 = 6 > 0$ and $\lambda_2 = 1 > 0$, **$A$ is strictly Positive Definite ($A \succ 0$)**.

### Numerical 2: Explained Variance Ratio in PCA
A 4D covariance matrix $\Sigma$ has eigenvalues $\lambda = [6.0, 2.5, 1.0, 0.5]$. How much variance is captured by keeping the top $k = 2$ principal components?

**Solution:**
Total variance $= \text{tr}(\Sigma) = 6.0 + 2.5 + 1.0 + 0.5 = 10.0$.
Explained variance ratio of top 2 PCs $= \frac{6.0 + 2.5}{10.0} = \frac{8.5}{10.0} = \mathbf{85\%}$.

---

### Numerical 3: Spectral Decomposition $A = Q \Lambda Q^T$ Construction

Diagonalize $A = \begin{bmatrix} 3 & 1 \\ 1 & 3 \end{bmatrix}$ into $Q \Lambda Q^T$.

**Solution:**
1. Eigenvalues: $(3-\lambda)^2 - 1 = 0 \implies \lambda_1 = 4, \lambda_2 = 2$.
2. Unit eigenvectors: $\mathbf{q}_1 = \frac{1}{\sqrt{2}}[1, 1]^T$, $\mathbf{q}_2 = \frac{1}{\sqrt{2}}[1, -1]^T$.
3. Verify rank-1 sum: $4\mathbf{q}_1\mathbf{q}_1^T + 2\mathbf{q}_2\mathbf{q}_2^T = 2\begin{bmatrix} 1 & 1 \\ 1 & 1 \end{bmatrix} + 1\begin{bmatrix} 1 & -1 \\ -1 & 1 \end{bmatrix} = \begin{bmatrix} 3 & 1 \\ 1 & 3 \end{bmatrix}$.

### Numerical 4: Rayleigh Quotient Bounds

For $A = \begin{bmatrix} 3 & 1 \\ 1 & 3 \end{bmatrix}$, evaluate $R_A(\mathbf{x}) = \frac{\mathbf{x}^T A \mathbf{x}}{\mathbf{x}^T \mathbf{x}}$ at $\mathbf{x} = [1, 0]^T$ and verify it lies inside $[\lambda_{\min}, \lambda_{\max}] = [2, 4]$.

**Solution:**
$R_A([1, 0]^T) = \frac{3(1)^2 + 2(1)(0) + 3(0)^2}{1^2 + 0^2} = \mathbf{3.0} \in [2, 4]$.

---

## 6. Common Pitfalls & Summary Checklist

- **Pitfall 1 — Forgetting to Center Data Before PCA:** If data is not zero-mean, $\frac{1}{N}X^T X$ is the uncentered second-moment matrix, so the first "principal component" points toward the data mean instead of the direction of maximum spread!
- **Pitfall 2 — Asymmetric Matrices Need Not Have Real Eigenvalues:** The Spectral Theorem $A = Q \Lambda Q^T$ requires $A = A^T$; asymmetric matrices can have complex eigenvalues or fail to be diagonalizable.

**Checklist:**
- [ ] Prove that symmetric matrices have real eigenvalues and orthogonal eigenvectors.
- [ ] Derive PCA using the Rayleigh quotient / Lagrange multiplier.
- [ ] Run [week03_spectral_pytorch.py](week03_spectral_pytorch.py) to verify spectral decomposition and PCA.
