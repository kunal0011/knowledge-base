# Chapter 7: The Singular Value Decomposition (SVD)

> **Reference:** Gilbert Strang, *Introduction to Linear Algebra*, Ch. 7 (Sections 7.1–7.4)  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch07_svd.py](ch07_svd.py)

---

## 7.1 Why Do We Need SVD? (The Problem Eigendecomposition Can't Solve)

In Chapter 6, $A = S \Lambda S^{-1}$ had two big limitations:
1. $A$ **must be square** ($n \times n$), whereas real data matrices ($m$ users $\times$ $n$ movies) are **rectangular**.
2. Even for square matrices, eigenvectors in $S$ are usually **not perpendicular** (and sometimes don't even exist!).

**Strang's Big Idea:** What if we use **two different** orthonormal bases — $V$ for the input space $\mathbb{R}^n$ and $U$ for the output space $\mathbb{R}^m$ — so that $A$ maps each $v_i$ onto $\sigma_i u_i$ with **zero rotation mixing**?

$$
A v_i = \sigma_i u_i \quad (i = 1, \dots, r) \iff A V = U \Sigma \iff A = U \Sigma V^\top
$$

Every single matrix in existence — square or rectangular, invertible or singular — has an SVD!

---

## 7.2 Bases and Matrices in the SVD ($A = U \Sigma V^\top$)

Look at how the SVD simultaneously diagonalizes **all four fundamental subspaces**:
- $v_1, \dots, v_r$: orthonormal basis for the **Row Space $C(A^\top)$** ($\dim = r$).
- $v_{r+1}, \dots, v_n$: orthonormal basis for the **Nullspace $N(A)$** ($\dim = n - r$).
- $u_1, \dots, u_r$: orthonormal basis for the **Column Space $C(A)$** ($\dim = r$).
- $u_{r+1}, \dots, u_m$: orthonormal basis for the **Left Nullspace $N(A^\top)$** ($\dim = m - r$).

### How to Compute $U, \Sigma, V$ by Hand (and Why It Works)
Multiply $A^\top$ by $A$ to eliminate $U$ ($U^\top U = I$):

$$
A^\top A = (V \Sigma^\top U^\top)(U \Sigma V^\top) = V (\Sigma^\top \Sigma) V^\top
$$

Because $A^\top A$ is **symmetric positive semidefinite**:
1. Find the orthonormal eigenvectors $v_1, \dots, v_n$ of $A^\top A$ and eigenvalues $\lambda_i = \sigma_i^2 \ge 0$.
2. Singular values are $\sigma_i = \sqrt{\lambda_i}$ (sorted $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_r > 0$).
3. Compute $u_i = \frac{1}{\sigma_i} A v_i$ for $i = 1, \dots, r$ (automatically orthonormal!).

### Image Compression & Eckart-Young Theorem
Expanding $A = \sigma_1 u_1 v_1^\top + \sigma_2 u_2 v_2^\top + \dots + \sigma_r u_r v_r^\top$ writes $A$ as a sum of **rank-1** pieces sorted from largest $\sigma_1$ to smallest $\sigma_r$. Keeping only the top $k$ terms gives the **closest possible rank-$k$ matrix** $A_k$ to $A$!

---

## 7.3 Principal Component Analysis (PCA by the SVD)

Suppose you have $n$ data points in $\mathbb{R}^m$ (e.g., height, weight, age).
1. **Center the data:** Subtract the mean from every row so $A_0$ has zero mean.
2. **What PCA seeks:** The direction $u_1$ along which the data spreads out the **most** (maximum variance!).
3. **Why SVD gives PCA directly:** The sample covariance matrix is $S = \frac{1}{n-1} A_0 A_0^\top = U \left(\frac{\Sigma \Sigma^\top}{n-1}\right) U^\top$. So the principal axes are just the **left singular vectors $u_1, u_2, \dots$** of $A_0$, with variances $\frac{\sigma_i^2}{n-1}$!

---

## 7.4 The Geometry of the SVD & Polar Decomposition

1. **Circle $\to$ Ellipse:** Take every unit vector $x$ on the circle $\|x\| = 1$ in $\mathbb{R}^2$. As $x$ walks around the circle, $Ax$ traces an **ellipse** whose semi-axes point along $u_1, u_2$ with lengths $\sigma_1, \sigma_2$!
2. **Polar Decomposition ($A = Q H$):** Just like a complex number $z = e^{i\theta} r$ splits into a rotation times a positive stretch, every square matrix splits into an orthogonal matrix $Q = U V^\top$ times a symmetric positive semidefinite stretch $H = V \Sigma V^\top$:

$$
A = U \Sigma V^\top = (U V^\top)(V \Sigma V^\top) = Q H
$$
