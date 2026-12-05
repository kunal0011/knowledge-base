# Chapter 4: Matrix Decompositions and SVD

> **Reference:** Deisenroth, Faisal, Ong — *Mathematics for Machine Learning*, Ch. 4  
> **Companion Lab:** [ch04_decompositions.py](ch04_decompositions.py) | **Quiz:** [02-Quiz-and-Solutions.md](02-Quiz-and-Solutions.md)

---

## 1. Determinant and Trace

For a square matrix $A \in \mathbb{R}^{n \times n}$:
- **Determinant $\det(A)$:** Signed volume scaling factor of the linear map $x \mapsto Ax$.
  - $A$ is invertible iff $\det(A) \neq 0$.
  - $\det(AB) = \det(A)\det(B)$, $\det(A^\top) = \det(A)$, $\det(cA) = c^n \det(A)$.
  - **Characteristic polynomial:** $p_A(\lambda) = \det(A - \lambda I) = 0$.
- **Trace $\operatorname{tr}(A) = \sum_{i=1}^n A_{ii}$:**
  - Linear and **cyclic-invariant**: $\operatorname{tr}(ABC) = \operatorname{tr}(CAB) = \operatorname{tr}(BCA)$.
  - $\operatorname{tr}(A) = \sum_{i=1}^n \lambda_i$ and $\det(A) = \prod_{i=1}^n \lambda_i$.
  - **Frobenius norm:** $\|A\|_F = \sqrt{\operatorname{tr}(A^\top A)} = \sqrt{\sum_{i,j} A_{ij}^2}$.

---

## 2. Eigenvalues, Eigenvectors & Spectral Theorem

A nonzero vector $x \in \mathbb{R}^n$ is an **eigenvector** of $A$ with **eigenvalue** $\lambda$ if:

$$
A x = \lambda x
$$

### Spectral Theorem (Symmetric Matrices)
If $A \in \mathbb{R}^{n \times n}$ is **symmetric** ($A = A^\top$), then:
1. All eigenvalues $\lambda_1, \dots, \lambda_n$ are **real**.
2. Eigenvectors for distinct eigenvalues are **orthogonal**.
3. $A$ admits an **orthogonal eigendecomposition**:

$$
A = P D P^\top = \sum_{i=1}^n \lambda_i p_i p_i^\top
$$

where $P^\top P = I_n$ and $D = \operatorname{diag}(\lambda_1, \dots, \lambda_n)$.

---

## 3. Cholesky Decomposition

Every symmetric positive definite (SPD) matrix $A \succ 0$ has a unique factorization:

$$
A = L L^\top
$$

where $L$ is lower-triangular with strictly positive diagonal entries $L_{ii} > 0$.
- **Why it matters in ML:** Sampling $x \sim \mathcal{N}(\mu, \Sigma)$ via $x = \mu + L \epsilon$ ($\epsilon \sim \mathcal{N}(0, I)$), and computing $\log\det(\Sigma) = 2 \sum_{i=1}^n \log L_{ii}$ in $O(n^3/3)$ with twice the speed of LU and high numerical stability.

### Worked Numerical 1: Cholesky Factorization
Factorize $A = \begin{bmatrix} 4 & 2 \\ 2 & 10 \end{bmatrix} = L L^\top$.

**Solution:**
- $L_{11} = \sqrt{4} = 2$
- $L_{21} = \frac{2}{L_{11}} = 1$
- $L_{22} = \sqrt{10 - L_{21}^2} = \sqrt{10 - 1} = 3$

Thus $L = \begin{bmatrix} 2 & 0 \\ 1 & 3 \end{bmatrix}$ and $\det(A) = (2 \cdot 3)^2 = 36$.

---

## 4. Singular Value Decomposition (SVD)

Every matrix $A \in \mathbb{R}^{m \times n}$ (even rectangular or singular!) admits a factorization:

$$
A = U \Sigma V^\top = \sum_{i=1}^r \sigma_i u_i v_i^\top
$$

where:
- $U \in \mathbb{R}^{m \times m}$ is orthogonal (**left singular vectors**, eigenvectors of $AA^\top$)
- $V \in \mathbb{R}^{n \times n}$ is orthogonal (**right singular vectors**, eigenvectors of $A^\top A$)
- $\Sigma \in \mathbb{R}^{m \times n}$ is diagonal with **singular values** $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_r > 0$, where $r = \operatorname{rank}(A)$ and $\sigma_i = \sqrt{\lambda_i(A^\top A)}$.

### Geometric Interpretation of SVD
Any linear map $x \mapsto Ax$ decomposes into three elementary actions:
1. $V^\top x$: **Rotate/reflect** in domain $\mathbb{R}^n$
2. $\Sigma (V^\top x)$: **Stretch/embed** along coordinate axes by $\sigma_i$ (zeroing $n-r$ directions)
3. $U(\Sigma V^\top x)$: **Rotate/reflect** in codomain $\mathbb{R}^m$

### Moore-Penrose Pseudoinverse
Using the compact SVD $A = U_r \Sigma_r V_r^\top$:

$$
A^+ = V_r \Sigma_r^{-1} U_r^\top
$$

gives the **minimum-norm least-squares solution** $x^* = A^+ b = \arg\min_{x} \|Ax - b\|_2$.

---

## 5. Matrix Approximation: Eckart-Young-Mirsky Theorem

Given $A \in \mathbb{R}^{m \times n}$ of rank $r$, the optimal rank-$k$ ($k \le r$) approximation in both spectral norm $\|\cdot\|_2$ and Frobenius norm $\|\cdot\|_F$ is the **truncated SVD**:

$$
\hat{A}_k = \sum_{i=1}^k \sigma_i u_i v_i^\top
$$

with exact approximation errors:

$$
\|A - \hat{A}_k\|_2 = \sigma_{k+1}, \qquad \|A - \hat{A}_k\|_F = \sqrt{\sum_{i=k+1}^r \sigma_i^2}
$$

### Worked Numerical 2: Rank-1 SVD Approximation
Let $A = \begin{bmatrix} 3 & 0 \\ 4 & 0 \end{bmatrix}$? Better: $A = \begin{bmatrix} 3 & 2 \\ 2 & 3 \end{bmatrix}$ (symmetric PSD).
- Eigenvalues of $A$: $\lambda_1 = 5$ with $v_1 = \frac{1}{\sqrt{2}}[1, 1]^\top$, $\lambda_2 = 1$ with $v_2 = \frac{1}{\sqrt{2}}[1, -1]^\top$.
- Since $A \succ 0$, $\sigma_1 = 5, \sigma_2 = 1$, $u_i = v_i$.
- Best rank-1 approximation:

$$
\hat{A}_1 = 5 \cdot \frac{1}{2} \begin{bmatrix} 1 \\ 1 \end{bmatrix} \begin{bmatrix} 1 & 1 \end{bmatrix} = \begin{bmatrix} 2.5 & 2.5 \\ 2.5 & 2.5 \end{bmatrix}
$$

- Spectral error: $\|A - \hat{A}_1\|_2 = \sigma_2 = 1$. Frobenius error: $\|A - \hat{A}_1\|_F = \sigma_2 = 1$.

---

## 6. Connections to Production ML & Deep Learning

| Concept | Production ML / DL Application |
| :--- | :--- |
| **Truncated SVD** | **LoRA Initialization (PiSSA) & Weight Compression:** Factorizing weight matrices $W \approx U_k \Sigma_k V_k^\top$ reduces memory from $O(mn)$ to $O(k(m+n))$. |
| **Spectral Norm $\sigma_1(W)$** | **Spectral Normalization in GANs & Lipschitz Networks:** Constraining $\sigma_1(W_l) \le 1$ bounds network Lipschitz constant $\prod_l \sigma_1(W_l)$. |
| **Cholesky $L L^\top$** | **Gaussian Processes & Reparameterization Trick:** $z = \mu + L \epsilon$ enables backpropagation through multivariate Gaussian latent variables. |
| **Pseudoinverse $A^+$** | **Ridge / Ill-Conditioned Linear Solvers:** Tikhonov regularization replaces $\sigma_i^{-1}$ with $\frac{\sigma_i}{\sigma_i^2 + \lambda}$, damping small singular values. |
