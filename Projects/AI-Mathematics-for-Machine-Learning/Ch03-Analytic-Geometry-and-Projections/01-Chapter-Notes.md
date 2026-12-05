# Chapter 3: Analytic Geometry and Orthogonal Projections

> **Reference:** Deisenroth, Faisal, Ong — *Mathematics for Machine Learning*, Ch. 3  
> **Companion Lab:** [ch03_analytic_geometry.py](ch03_analytic_geometry.py) | **Quiz:** [02-Quiz-and-Solutions.md](02-Quiz-and-Solutions.md)

---

## 1. Norms and Inner Products

### Norms
A norm $\|\cdot\| : V \to \mathbb{R}_{\ge 0}$ satisfies:
1. **Absolute homogeneity:** $\|\lambda x\| = |\lambda| \|x\|$
2. **Triangle inequality:** $\|x + y\| \le \|x\| + \|y\|$
3. **Positive definiteness:** $\|x\| = 0 \iff x = 0$

Common norms in ML:
- **$\ell_1$ (Manhattan) norm:** $\|x\|_1 = \sum_{i=1}^n |x_i|$ (promotes sparsity in Lasso)
- **$\ell_2$ (Euclidean) norm:** $\|x\|_2 = \sqrt{\sum_{i=1}^n x_i^2}$ (ridge penalty, weight decay)
- **$\ell_\infty$ norm:** $\|x\|_\infty = \max_i |x_i|$ (adversarial $\ell_\infty$ perturbations)

### General Inner Products
An inner product $\langle \cdot, \cdot \rangle : V \times V \to \mathbb{R}$ is a **symmetric, bilinear, positive-definite** mapping.
- Every symmetric positive definite (SPD) matrix $A \succ 0$ induces a valid inner product on $\mathbb{R}^n$:

$$
\langle x, y \rangle_A = x^\top A y
$$

- **Induced norm:** $\|x\| = \sqrt{\langle x, x \rangle}$.
- **Cauchy-Schwarz inequality:** $|\langle x, y \rangle| \le \|x\| \|y\|$, with equality iff $x, y$ are linearly dependent.
- **Angle $\omega$:**

$$
\cos \omega = \frac{\langle x, y \rangle}{\|x\| \|y\|}
$$

### Worked Numerical 1: Non-Euclidean SPD Inner Product & Angle
Let $A = \begin{bmatrix} 2 & 1 \\ 1 & 3 \end{bmatrix} \succ 0$, $x = \begin{bmatrix} 1 \\ 0 \end{bmatrix}$, $y = \begin{bmatrix} 0 \\ 1 \end{bmatrix}$. Compute $\|x\|_A$, $\|y\|_A$, and $\cos\omega_A$.

**Solution:**
- $\langle x, x \rangle_A = x^\top A x = 2 \implies \|x\|_A = \sqrt{2}$
- $\langle y, y \rangle_A = y^\top A y = 3 \implies \|y\|_A = \sqrt{3}$
- $\langle x, y \rangle_A = x^\top A y = 1$
- $\cos\omega_A = \frac{1}{\sqrt{2}\sqrt{3}} = \frac{1}{\sqrt{6}} \approx 0.4082$. Notice that standard orthogonal vectors $e_1, e_2$ are **not** $A$-orthogonal!

---

## 2. Orthonormal Bases, Orthogonal Matrices & Gram-Schmidt

### Orthonormal Basis (ONB)
A basis $(b_1, \dots, b_n)$ is **orthonormal** if $\langle b_i, b_j \rangle = \delta_{ij}$.
- **Coordinate extraction is $O(nd)$ without matrix inversion:** $x = \sum_{i=1}^n \langle x, b_i \rangle b_i$.

### Orthogonal Matrices ($Q^\top Q = Q Q^\top = I$)
A square matrix $Q \in \mathbb{R}^{n \times n}$ is **orthogonal** iff $Q^{-1} = Q^\top$.
Key invariances:
- **Length preservation:** $\|Qx\|_2 = \sqrt{x^\top Q^\top Q x} = \|x\|_2$
- **Angle preservation:** $\langle Qx, Qy \rangle = \langle x, y \rangle$
- **Determinant:** $\det(Q) \in \{+1, -1\}$ ($+1$ = proper rotation, $-1$ = reflection).

### Gram-Schmidt Orthogonalization
Given linearly independent $(x_1, \dots, x_k)$, iteratively remove projections onto previously constructed orthogonal vectors:

$$
u_1 = x_1, \quad u_j = x_j - \sum_{i=1}^{j-1} \frac{\langle x_j, u_i \rangle}{\|u_i\|^2} u_i, \quad e_j = \frac{u_j}{\|u_j\|}
$$

In matrix form, $X = Q R$ (**QR Decomposition**), where $Q$ has orthonormal columns and $R$ is upper triangular.

---

## 3. Orthogonal Projections

### Projection onto a 1D Subspace $U = \operatorname{span}(b)$
We seek $\pi_U(x) = \lambda b$ such that the residual $x - \pi_U(x) \perp b$:

$$
\langle x - \lambda b, b \rangle = 0 \implies \lambda = \frac{\langle x, b \rangle}{\|b\|^2}
$$

In Euclidean space ($\langle x, y \rangle = x^\top y$), the **projection matrix** is rank-1:

$$
P_U = \frac{b b^\top}{\|b\|_2^2}
$$

### Projection onto a $k$-Dimensional Subspace $U = \operatorname{Im}(B)$
Let $B = [b_1 \mid \dots \mid b_k] \in \mathbb{R}^{n \times k}$ have linearly independent columns. For $\pi_U(x) = B \lambda$, orthogonality of the residual requires $B^\top (x - B \lambda) = 0$:

$$
B^\top B \lambda = B^\top x \implies \lambda = (B^\top B)^{-1} B^\top x
$$

Therefore:

$$
\pi_U(x) = B (B^\top B)^{-1} B^\top x, \quad P_U = B (B^\top B)^{-1} B^\top
$$

**Properties of any orthogonal projection matrix $P_U$:**
1. **Idempotent:** $P_U^2 = P_U$
2. **Symmetric:** $P_U^\top = P_U$
3. **Orthogonal complement:** $P_{U^\perp} = I - P_U$, and $\|x\|_2^2 = \|P_U x\|_2^2 + \|(I - P_U)x\|_2^2$.

### Worked Numerical 2: Projection onto a 2D Subspace
Project $x = [6, 0, 0]^\top$ onto $U = \operatorname{span}(b_1, b_2)$ with $b_1 = [1, 1, 1]^\top$, $b_2 = [0, 1, 2]^\top$.

**Solution:**
Let $B = \begin{bmatrix} 1 & 0 \\ 1 & 1 \\ 1 & 2 \end{bmatrix}$. Then:

$$
B^\top B = \begin{bmatrix} 3 & 3 \\ 3 & 5 \end{bmatrix}, \quad (B^\top B)^{-1} = \frac{1}{6} \begin{bmatrix} 5 & -3 \\ -3 & 3 \end{bmatrix}, \quad B^\top x = \begin{bmatrix} 6 \\ 0 \end{bmatrix}
$$

$$
\lambda = \frac{1}{6} \begin{bmatrix} 5 & -3 \\ -3 & 3 \end{bmatrix} \begin{bmatrix} 6 \\ 0 \end{bmatrix} = \begin{bmatrix} 5 \\ -3 \end{bmatrix} \implies \pi_U(x) = B\lambda = \begin{bmatrix} 5 \\ 2 \\ -1 \end{bmatrix}
$$

Check residual: $x - \pi_U(x) = [1, -2, 1]^\top$. Indeed $B^\top [1, -2, 1]^\top = [0, 0]^\top$!

---

## 4. Rotations & Inner Product of Functions

### 2D & $n$D Givens Rotations
A counterclockwise rotation by $\theta$ in $\mathbb{R}^2$ is:

$$
R(\theta) = \begin{bmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{bmatrix}
$$

In $n$ dimensions, a **Givens rotation** $G(i, j, \theta)$ rotates only the $(i, j)$-plane while leaving all other $n - 2$ coordinates invariant.

### Inner Product of Functions (Kernel & Fourier Bridge)
For square-integrable functions $u, v \in L^2([a, b])$:

$$
\langle u, v \rangle = \int_a^b u(x) v(x) \, dx
$$

Orthonormal bases in function space (Fourier sines/cosines, Legendre polynomials, Mercer eigenfunctions) generalize finite-dimensional projections directly to **Kernel Ridge Regression** and **Gaussian Processes**.

---

## 5. Connections to Production ML & Deep Learning

| Concept | Production ML / DL Application |
| :--- | :--- |
| **Givens / Block $2\times 2$ Rotations** | **RoPE (Rotary Position Embeddings):** Rotates $(q_{2i}, q_{2i+1})$ by $m\theta_i$ so $\langle R_m q, R_n k \rangle$ depends only on relative offset $m - n$. |
| **Orthogonal Matrices** | **Orthogonal Weight Initialization & Cayley/Householder Layers:** Keeps Jacobian singular values at $1$ across deep layers, preventing vanishing/exploding gradients. |
| **Orthogonal Projection $P_U$** | **OLS, Residual Connections & LoRA/Subspace Editing:** Model-editing methods (e.g., null-space projection for unlearning) project weight updates onto $\ker(K)$. |
| **Cosine Similarity** | **Contrastive Learning (CLIP, InfoNCE) & Vector Search:** $\ell_2$-normalizes embeddings onto the unit hypersphere $\mathbb{S}^{d-1}$. |
