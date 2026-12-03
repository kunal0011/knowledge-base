# Week 04: Singular Value Decomposition (SVD), Low-Rank Approximation, and Pseudoinverse

> **Course:** Mathematics for Machine Learning (IISc Bengaluru — Prof. A. P. Prathosh NPTEL Style)  
> **Prerequisites:** [Week 03: Spectral Theory & PSD](../Week-03-Spectral-Theory-and-PSD/01-Lecture-Notes.md)  
> **Companion Lab:** [week04_svd_pytorch.py](week04_svd_pytorch.py)

---

## 1. Intuition & Motivation (101 Story)

In Week 03, the Spectral Theorem ($A = Q \Lambda Q^T$) gave us a magical decomposition—but **only for square, symmetric matrices**!
In the real world of Machine Learning, almost no data matrix is square or symmetric:
- A Netflix user-movie rating matrix is $400{,}000 \times 17{,}000$.
- A word-document matrix is $50{,}000 \times 1{,}000{,}000$.
- A neural network weight matrix is $4096 \times 14336$ (and asymmetric!).

**Singular Value Decomposition (SVD)** is the crown jewel of Linear Algebra because it works for **every** matrix $A \in \mathbb{R}^{m \times n}$—rectangular, singular, rank-deficient, anything! It says that *any* linear map $A : \mathbb{R}^n \to \mathbb{R}^m$ can be broken into three elementary steps:
1. **Rotate/reflect** in the input space ($V^T$)
2. **Stretch** along orthogonal axes by non-negative singular values ($\Sigma$) and pad/truncate dimensions
3. **Rotate/reflect** in the output space ($U$)

---

## 2. Key Idea & Geometric Interpretation

### 2.1 Geometric Picture: Unit Sphere $\to$ Ellipsoid
Take the unit sphere $\{\mathbf{x} \in \mathbb{R}^n : \|\mathbf{x}\|_2 = 1\}$ and pass it through *any* matrix $A \in \mathbb{R}^{m \times n}$. Its image $\{A\mathbf{x}\}$ is an **$r$-dimensional ellipsoid** in $\mathbb{R}^m$!
- The **right singular vectors** $\mathbf{v}_1, \dots, \mathbf{v}_r$ are an orthonormal basis in $\mathbb{R}^n$ that map directly onto the **principal semi-axes** $\sigma_1 \mathbf{u}_1, \dots, \sigma_r \mathbf{u}_r$ of that ellipsoid:

$$
A \mathbf{v}_i = \sigma_i \mathbf{u}_i \qquad (i = 1, \dots, r)
$$

- The **singular values** $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_r > 0$ are the exact lengths of the ellipsoid's semi-axes!

### 2.2 The Four Fundamental Subspaces Revealed by SVD
Let $A = U \Sigma V^T$ with $U \in \mathbb{R}^{m \times m}$, $\Sigma \in \mathbb{R}^{m \times n}$, $V \in \mathbb{R}^{n \times n}$, and $\text{rank}(A) = r$:
- First $r$ columns of $U$ ($\mathbf{u}_1, \dots, \mathbf{u}_r$) $\to$ orthonormal basis for **Column Space** $\mathcal{C}(A)$.
- Last $m - r$ columns of $U$ ($\mathbf{u}_{r+1}, \dots, \mathbf{u}_m$) $\to$ orthonormal basis for **Left Null Space** $\mathcal{N}(A^T)$.
- First $r$ columns of $V$ ($\mathbf{v}_1, \dots, \mathbf{v}_r$) $\to$ orthonormal basis for **Row Space** $\mathcal{C}(A^T)$.
- Last $n - r$ columns of $V$ ($\mathbf{v}_{r+1}, \dots, \mathbf{v}_n$) $\to$ orthonormal basis for **Null Space** $\mathcal{N}(A)$.

---

## 3. Mathematical Formulation & Complete Derivations

### 3.1 Connecting SVD to Spectral Decomposition of $A^T A$ and $A A^T$
Given $A = U \Sigma V^T$:

$$
A^T A = (V \Sigma^T U^T)(U \Sigma V^T) = V (\Sigma^T \Sigma) V^T
$$

$$
A A^T = (U \Sigma V^T)(V \Sigma^T U^T) = U (\Sigma \Sigma^T) U^T
$$

Look at what this proves:
1. The columns of $V$ are **orthonormal eigenvectors of $A^T A$**.
2. The columns of $U$ are **orthonormal eigenvectors of $A A^T$**.
3. The non-zero eigenvalues of both $A^T A$ and $A A^T$ are $\lambda_i = \sigma_i^2$, so **$\sigma_i = \sqrt{\lambda_i(A^T A)}$**!

**Rank-1 Outer Product Expansion:**

$$
A = \sum_{i=1}^r \sigma_i \mathbf{u}_i \mathbf{v}_i^T
$$

Keeping only the top $k < r$ terms gives $A_k = \sum_{i=1}^k \sigma_i \mathbf{u}_i \mathbf{v}_i^T$, storing $k(m + n + 1)$ numbers instead of $mn$!

### 3.2 Eckart-Young-Mirsky Theorem (Optimal Low-Rank Approximation)
**Theorem:** Among all matrices $B \in \mathbb{R}^{m \times n}$ with $\text{rank}(B) \le k$, the truncated SVD $A_k = \sum_{i=1}^k \sigma_i \mathbf{u}_i \mathbf{v}_i^T$ minimizes **both** the spectral norm and Frobenius norm errors:

$$
\min_{\text{rank}(B) \le k} \|A - B\|_2 = \|A - A_k\|_2 = \sigma_{k+1}
$$

$$
\min_{\text{rank}(B) \le k} \|A - B\|_F = \|A - A_k\|_F = \sqrt{\sum_{i=k+1}^r \sigma_i^2}
$$

Moreover, $\|A\|_F^2 = \text{tr}(A^T A) = \sum_{i=1}^r \sigma_i^2$ and $\|A\|_2 = \sigma_1$.

### 3.3 Moore-Penrose Pseudoinverse ($A^+$) & Minimum-Norm Least Squares
Using the thin SVD $A = U_r \Sigma_r V_r^T$ (where $\Sigma_r = \text{diag}(\sigma_1, \dots, \sigma_r)$ is invertible):

$$
A^+ = V_r \Sigma_r^{-1} U_r^T = \sum_{i=1}^r \frac{1}{\sigma_i} \mathbf{v}_i \mathbf{u}_i^T \in \mathbb{R}^{n \times m}
$$

Why is $\hat{\mathbf{x}} = A^+ \mathbf{b}$ universal?
- **Overdetermined ($m > n$, full column rank):** $A^+ = (A^T A)^{-1} A^T$, recovering the exact OLS solution!
- **Underdetermined ($m < n$, infinitely many solutions):** $A^+ = A^T (A A^T)^{-1}$ (when full row rank), returning the unique solution **with minimum Euclidean norm** $\|\hat{\mathbf{x}}\|_2$ (because $A^+\mathbf{b} \in \mathcal{C}(A^T) \perp \mathcal{N}(A)$, so it has zero null-space component!).

---

## 4. Research Context & Landmark References

| Reference | Authors / Year | Relevance to ML |
| :--- | :--- | :--- |
| **Eckart-Young-Mirsky Theorem** | Eckart & Young (1936); Mirsky (1960) | Foundation of PCA, Latent Semantic Analysis (LSA), and low-rank weight compression. |
| **LoRA / Weight Compression** | Hu et al. (2021) | Exploits low effective rank of $\Delta W$ in Transformer adaptation. |

---

## 5. Worked Numericals

### Numerical 1: Computing SVD and Pseudoinverse by Hand
Let $A = \begin{bmatrix} 3 & 0 \\ 0 & -2 \\ 0 & 0 \end{bmatrix}$. Find its singular values $\sigma_1, \sigma_2$, $A^+$, $\|A\|_2$, and $\|A\|_F$.

**Solution:**
1. $A^T A = \begin{bmatrix} 9 & 0 \\ 0 & 4 \end{bmatrix}$ has eigenvalues $9, 4$ and eigenvectors $\mathbf{v}_1 = [1, 0]^T, \mathbf{v}_2 = [0, 1]^T$.
2. Singular values: $\sigma_1 = \sqrt{9} = 3$, $\sigma_2 = \sqrt{4} = 2$ (remember singular values are always $\ge 0$, even though $A_{2,2} = -2$!).
3. Left singular vectors: $\mathbf{u}_1 = \frac{1}{3}A\mathbf{v}_1 = [1, 0, 0]^T$, $\mathbf{u}_2 = \frac{1}{2}A\mathbf{v}_2 = [0, -1, 0]^T$ (the negative sign goes into $\mathbf{u}_2$, keeping $\sigma_2 = +2$!).
4. Pseudoinverse:

$$
A^+ = \frac{1}{3}\mathbf{v}_1\mathbf{u}_1^T + \frac{1}{2}\mathbf{v}_2\mathbf{u}_2^T = \begin{bmatrix} 1/3 & 0 & 0 \\ 0 & -1/2 & 0 \end{bmatrix}
$$

5. Norms: $\|A\|_2 = \sigma_1 = 3$, $\|A\|_F = \sqrt{3^2 + 2^2} = \sqrt{13}$.

### Numerical 2: Best Rank-1 Approximation Error
A matrix $A$ has singular values $\sigma = [10, 4, 3, 0]$. What is the Frobenius error $\|A - A_1\|_F$ of its best rank-1 approximation $A_1$?

**Solution:**

$$
\|A - A_1\|_F = \sqrt{\sigma_2^2 + \sigma_3^2} = \sqrt{4^2 + 3^2} = \sqrt{16 + 9} = \sqrt{25} = 5
$$

---

### Numerical 3: Condition Number $\kappa_2(A)$ and Error Amplification

A matrix $A$ has singular values $\sigma_1 = 20, \sigma_2 = 0.05$. Compute $\kappa_2(A)$ and the maximum factor by which a $0.1\%$ relative error in $\mathbf{b}$ can distort $\mathbf{x} = A^{-1}\mathbf{b}$.

**Solution:**
$\kappa_2(A) = \frac{\sigma_1}{\sigma_2} = \frac{20}{0.05} = \mathbf{400}$. Thus a $0.1\%$ error in $\mathbf{b}$ can amplify up to $400 \times 0.1\% = \mathbf{40\%}$ error in $\mathbf{x}$!

### Numerical 4: Minimum-Norm Solution of an Underdetermined System

Solve $x_1 + 2x_2 = 5$ for the minimum-$\ell_2$-norm solution $\hat{\mathbf{x}} = A^+ b$ where $A = [1, 2]$.

**Solution:**
$A A^T = 1^2 + 2^2 = 5$, so $A^+ = A^T (A A^T)^{-1} = \frac{1}{5}\begin{bmatrix} 1 \\ 2 \end{bmatrix}$, giving $\hat{\mathbf{x}} = A^+ (5) = \mathbf{[1, 2]^T}$ (with $\|\hat{\mathbf{x}}\|_2^2 = 5$).

---

## 6. Common Pitfalls & Summary Checklist

- **Pitfall 1 — Negative Singular Values:** Singular values are **always non-negative** ($\sigma_i \ge 0$). Any negative sign from an eigenvalue of a symmetric matrix moves into $\mathbf{u}_i$ (or $\mathbf{v}_i$).
- **Pitfall 2 — Condition Number from SVD:** $\kappa_2(A) = \frac{\sigma_{\max}(A)}{\sigma_{\min}(A)}$, measuring how much relative input/measurement error can amplify when solving $A\mathbf{x} = \mathbf{b}$.

**Checklist:**
- [ ] Compute SVD via $A^T A$ and $A A^T$ and list all 4 subspaces from $U, V$.
- [ ] Apply Eckart-Young-Mirsky for $\|A - A_k\|_2$ and $\|A - A_k\|_F$.
- [ ] Run [week04_svd_pytorch.py](week04_svd_pytorch.py) to verify SVD low-rank approximation and pseudoinverse.
