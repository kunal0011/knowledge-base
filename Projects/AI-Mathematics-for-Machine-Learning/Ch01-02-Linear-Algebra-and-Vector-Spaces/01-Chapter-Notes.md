# Chapters 1–2: Linear Algebra and Vector Spaces

> **Reference:** Deisenroth, Faisal, Ong — *Mathematics for Machine Learning*, Ch. 1–2  
> **Companion Lab:** [ch01_02_linear_algebra.py](ch01_02_linear_algebra.py) | **Quiz:** [02-Quiz-and-Solutions.md](02-Quiz-and-Solutions.md)

---

## 1. Core Intuition: Why Linear Algebra?

Every dataset of $N$ observations in $D$ features forms a design matrix $X \in \mathbb{R}^{N \times D}$. Linear models, neural network layers ($y = Wx + b$), attention projections ($Q = XW_Q$, $K = XW_K$, $V = XW_V$), and state-space updates are all **linear** or **affine** transformations between vector spaces.

---

## 2. Systems of Linear Equations & Gaussian Elimination

A system of $m$ linear equations in $n$ unknowns $x \in \mathbb{R}^n$ is written:

$$
A x = b, \quad A \in \mathbb{R}^{m \times n}, \; b \in \mathbb{R}^m
$$

### Solution Structure
The general solution set (when consistent, i.e., $\operatorname{rank}(A) = \operatorname{rank}([A \mid b])$) is an **affine subspace**:

$$
\mathcal{S} = \{ x_p + x_h : x_h \in \ker(A) \}
$$

where $x_p$ is any **particular solution** ($A x_p = b$) and $\ker(A) = \{ v \in \mathbb{R}^n : A v = 0 \}$ is the **null space** (homogeneous solutions).

### Reduced Row Echelon Form (RREF)
Elementary row operations (row swap, row scaling by $c \neq 0$, adding a multiple of one row to another) preserve the solution set:
- **Pivot columns** correspond to **basic variables**; their count equals $\operatorname{rank}(A)$.
- **Non-pivot columns** correspond to **free variables**; their count equals $\dim(\ker(A)) = n - \operatorname{rank}(A)$.

### Worked Numerical 1: General Solution via RREF
Solve $A x = b$ where:

$$
A = \begin{bmatrix} 1 & 2 & -1 & 3 \\ 2 & 4 & -1 & 7 \\ -1 & -2 & 2 & -2 \end{bmatrix}, \quad b = \begin{bmatrix} 2 \\ 5 \\ -1 \end{bmatrix}
$$

**Step 1 (Augmented Matrix & Elimination):**

$$
\left[\begin{array}{cccc|c}
1 & 2 & -1 & 3 & 2 \\
2 & 4 & -1 & 7 & 5 \\
-1 & -2 & 2 & -2 & -1
\end{array}\right]
\xrightarrow{\substack{R_2 \leftarrow R_2 - 2R_1 \\ R_3 \leftarrow R_3 + R_1}}
\left[\begin{array}{cccc|c}
1 & 2 & -1 & 3 & 2 \\
0 & 0 & 1 & 1 & 1 \\
0 & 0 & 1 & 1 & 1
\end{array}\right]
\xrightarrow{\substack{R_3 \leftarrow R_3 - R_2 \\ R_1 \leftarrow R_1 + R_2}}
\left[\begin{array}{cccc|c}
1 & 2 & 0 & 4 & 3 \\
0 & 0 & 1 & 1 & 1 \\
0 & 0 & 0 & 0 & 0
\end{array}\right]
$$

**Step 2 (Read off Particular & Homogeneous Solutions):**  
Pivots are in columns $1$ and $3$; free variables are $x_2 = s$, $x_4 = t$.
- $x_1 = 3 - 2s - 4t$
- $x_3 = 1 - t$

Thus:

$$
x = \begin{bmatrix} 3 \\ 0 \\ 1 \\ 0 \end{bmatrix} + s \begin{bmatrix} -2 \\ 1 \\ 0 \\ 0 \end{bmatrix} + t \begin{bmatrix} -4 \\ 0 \\ -1 \\ 1 \end{bmatrix}, \quad s, t \in \mathbb{R}
$$

Here $\operatorname{rank}(A) = 2$ and $\dim(\ker(A)) = 4 - 2 = 2$.

---

## 3. Matrix Algebra, Inverse, and Transpose

### Key Identities
- $(AB)^\top = B^\top A^\top$
- $(AB)^{-1} = B^{-1} A^{-1}$ (when both are invertible)
- $(A^\top)^{-1} = (A^{-1})^\top =: A^{-\top}$
- **Block Matrix Inverse (Schur Complement):** For invertible $A$ and Schur complement $S = D - C A^{-1} B$:

$$
\begin{bmatrix} A & B \\ C & D \end{bmatrix}^{-1} =
\begin{bmatrix}
A^{-1} + A^{-1} B S^{-1} C A^{-1} & -A^{-1} B S^{-1} \\
-S^{-1} C A^{-1} & S^{-1}
\end{bmatrix}
$$

This identity is foundational for **Gaussian conditioning** (Ch. 6) and **incremental Kalman / RLS updates**.

---

## 4. Vector Spaces, Subspaces, Independence, Basis, and Rank

### Vector Space & Subspace Test
A subset $U \subseteq V$ is a **vector subspace** iff:
1. $0 \in U$
2. Closed under addition: $u, w \in U \implies u + w \in U$
3. Closed under scalar multiplication: $u \in U, \lambda \in \mathbb{R} \implies \lambda u \in U$

### Linear Independence & Basis
Vectors $x_1, \dots, x_k \in V$ are **linearly independent** iff:

$$
\sum_{i=1}^k \lambda_i x_i = 0 \implies \lambda_1 = \dots = \lambda_k = 0
$$

A **basis** of $V$ is a linearly independent spanning set of $V$. Every basis of $V$ has the same cardinality $\dim(V)$.

### Four Fundamental Subspaces of $A \in \mathbb{R}^{m \times n}$
1. **Column Space (Image):** $\operatorname{Im}(A) = \{ Ax : x \in \mathbb{R}^n \} \subseteq \mathbb{R}^m$, dimension $r = \operatorname{rank}(A)$.
2. **Null Space (Kernel):** $\ker(A) = \{ x \in \mathbb{R}^n : Ax = 0 \} \subseteq \mathbb{R}^n$, dimension $n - r$.
3. **Row Space:** $\operatorname{Im}(A^\top) \subseteq \mathbb{R}^n$, dimension $r$.
4. **Left Null Space:** $\ker(A^\top) \subseteq \mathbb{R}^m$, dimension $m - r$.

### Rank-Nullity Theorem

$$
\dim(\ker(A)) + \dim(\operatorname{Im}(A)) = n
$$

---

## 5. Linear Mappings & Change of Basis

A map $\Phi : V \to W$ is **linear** iff $\Phi(\lambda x + \psi y) = \lambda \Phi(x) + \psi \Phi(y)$.

### Transformation Matrix Under Bases
Given ordered bases $B = (b_1, \dots, b_n)$ of $V$ and $C = (c_1, \dots, c_m)$ of $W$, the **transformation matrix** $A_\Phi \in \mathbb{R}^{m \times n}$ has $j$-th column equal to the coordinate vector of $\Phi(b_j)$ in basis $C$:

$$
\Phi(b_j) = \sum_{i=1}^m A_{ij} c_i
$$

### Basis Change Formula (Similarity)
If $\tilde{B} = (\tilde{b}_1, \dots, \tilde{b}_n)$ is a new basis of $V$ with $b_j \mapsto S$-coordinates and $\tilde{C}$ is a new basis of $W$ with change-of-basis matrix $T$, then:

$$
\tilde{A}_\Phi = T^{-1} A_\Phi S
$$

When $\Phi : V \to V$ is an endomorphism and we change basis via $P$ ($B \to \tilde{B}$), $\tilde{A}_\Phi = P^{-1} A_\Phi P$ (**matrix similarity**), which preserves determinant, trace, rank, and eigenvalues.

### Worked Numerical 2: Matrix of a Linear Map in a Non-Standard Basis
Let $\Phi : \mathbb{R}^2 \to \mathbb{R}^2$ have standard matrix $A = \begin{bmatrix} 3 & 1 \\ 0 & 2 \end{bmatrix}$. Find the matrix $\tilde{A}$ in basis $B = \left( \begin{bmatrix} 1 \\ 0 \end{bmatrix}, \begin{bmatrix} 1 \\ -1 \end{bmatrix} \right)$.

**Solution:**  
Set $P = \begin{bmatrix} 1 & 1 \\ 0 & -1 \end{bmatrix}$. Note $P^{-1} = \begin{bmatrix} 1 & 1 \\ 0 & -1 \end{bmatrix}$ (it is an involution: $P^2 = I$). Then:

$$
\tilde{A} = P^{-1} A P = \begin{bmatrix} 1 & 1 \\ 0 & -1 \end{bmatrix} \begin{bmatrix} 3 & 1 \\ 0 & 2 \end{bmatrix} \begin{bmatrix} 1 & 1 \\ 0 & -1 \end{bmatrix} = \begin{bmatrix} 3 & 3 \\ 0 & -2 \end{bmatrix} \begin{bmatrix} 1 & 1 \\ 0 & -1 \end{bmatrix} = \begin{bmatrix} 3 & 0 \\ 0 & 2 \end{bmatrix}
$$

In the eigenbasis $B$, $\Phi$ is diagonal!

---

## 6. Affine Spaces

An **affine subspace** $L = x_0 + U$ consists of a support point $x_0 \in V$ plus a direction vector subspace $U \subseteq V$.
- Unlike linear subspaces, $L$ does not need to contain $0$.
- **Affine combinations** require weights summing to $1$: $x = \sum_{i=1}^k \lambda_i x_i$ with $\sum_{i=1}^k \lambda_i = 1$.
- **Affine mapping:** $\phi(x) = A x + b$ can be written as a linear map in **homogeneous coordinates**:

$$
\begin{bmatrix} \phi(x) \\ 1 \end{bmatrix} = \begin{bmatrix} A & b \\ 0^\top & 1 \end{bmatrix} \begin{bmatrix} x \\ 1 \end{bmatrix}
$$

---

## 7. Connections to Production ML & Deep Learning

| Concept | Production ML / DL Application |
| :--- | :--- |
| **Low-Rank Matrix $A = UV^\top$** | **LoRA (Low-Rank Adaptation):** Fine-tuning weights $\Delta W = B A$ with $B \in \mathbb{R}^{d \times r}, A \in \mathbb{R}^{r \times k}, r \ll \min(d, k)$. |
| **Rank-Nullity / Kernel** | **Dead ReLUs & Representation Collapse:** Collapsed embeddings occupy a low-rank subspace $\operatorname{Im}(H) \subsetneq \mathbb{R}^d$. |
| **Change of Basis** | **Eigenvector / Whitening / RoPE:** Rotary Position Embeddings apply block-$2 \times 2$ basis rotations in $\mathbb{R}^d$. |
| **Homogeneous Coordinates** | **Neural Linear Layers & 3D Vision:** Fusing $Wx + b$ into a single GEMM with appended $1$s; SE(3) camera extrinsics. |
