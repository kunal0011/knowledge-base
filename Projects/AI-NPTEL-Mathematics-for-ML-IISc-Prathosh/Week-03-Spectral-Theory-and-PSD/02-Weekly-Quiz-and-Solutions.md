# Week 03: Weekly Quiz & Detailed Solutions

> **Topic:** Spectral Theorem, Positive Semidefinite Matrices, Rayleigh Quotient & PCA  
> **Instructions:** Solve all 6 questions before expanding the solutions.

---

### Question 1
Which of the following is **equivalent** to a real symmetric matrix $A \in \mathbb{R}^{n \times n}$ being **Positive Definite ($A \succ 0$)**?
- (A) All entries $A_{ij} > 0$
- (B) $\text{tr}(A) > 0$ and $\det(A) > 0$
- (C) All eigenvalues $\lambda_i > 0$ (equivalently, $\mathbf{x}^T A \mathbf{x} > 0$ for all $\mathbf{x} \neq \mathbf{0}$)
- (D) $A$ is invertible

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(C)**

**Step-by-Step Explanation:**
(A) is false: $\begin{bmatrix} 1 & 2 \\ 2 & 1 \end{bmatrix}$ has all positive entries, yet eigenvalues $3$ and $-1$ (indefinite!).
(B) is only sufficient for $2 \times 2$ matrices! For $3 \times 3$, eigenvalues $(-1, -2, 10)$ have $\text{tr} = 7 > 0$ and $\det = 20 > 0$, yet $A$ is indefinite!
Only **(C)** (all $\lambda_i > 0$, or Sylvester's criterion: all leading principal minors $> 0$) is necessary and sufficient.

</details>

---

### Question 2 (Numerical)
Let $A = \begin{bmatrix} 4 & 2 \\ 2 & 4 \end{bmatrix}$. Compute its eigenvalues $\lambda_1 \ge \lambda_2$ and the maximum value of the Rayleigh quotient $\max_{\mathbf{x} \neq \mathbf{0}} \frac{\mathbf{x}^T A \mathbf{x}}{\mathbf{x}^T \mathbf{x}}$.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **$\lambda_1 = 6, \lambda_2 = 2$; $\max R_A(\mathbf{x}) = 6$**

**Step-by-Step Explanation:**
1. Characteristic equation: $(4 - \lambda)^2 - 4 = 0 \implies 4 - \lambda = \pm 2 \implies \lambda_1 = 6, \lambda_2 = 2$.
2. By the Courant-Fischer / Rayleigh Quotient theorem, $\max_{\mathbf{x} \neq \mathbf{0}} R_A(\mathbf{x}) = \lambda_{\max} = 6$ (attained along $\mathbf{q}_1 = \frac{1}{\sqrt{2}}[1, 1]^T$).

</details>

---

### Question 3 (Numerical)
A $3 \times 3$ symmetric matrix $A$ has $\text{tr}(A) = 12$, $\det(A) = 48$, and one known eigenvalue $\lambda_1 = 6$. Find the other two eigenvalues $\lambda_2, \lambda_3$.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`4` and `2`**

**Step-by-Step Explanation:**
- Sum of eigenvalues equals trace: $\lambda_1 + \lambda_2 + \lambda_3 = 12 \implies \lambda_2 + \lambda_3 = 12 - 6 = 6$.
- Product of eigenvalues equals determinant: $\lambda_1 \lambda_2 \lambda_3 = 48 \implies \lambda_2 \lambda_3 = \frac{48}{6} = 8$.
- Solving $t^2 - 6t + 8 = (t - 4)(t - 2) = 0$ gives $\lambda_2 = 4, \lambda_3 = 2$.

</details>

---

### Question 4
For *any* real matrix $B \in \mathbb{R}^{m \times n}$ (possibly rectangular), what can we say about the matrix $M = B^T B \in \mathbb{R}^{n \times n}$?
- (A) $M$ is always strictly positive definite ($M \succ 0$).
- (B) $M$ is always symmetric and positive semidefinite ($M \succeq 0$).
- (C) $M$ can have negative eigenvalues if $B$ has negative entries.
- (D) $M$ is skew-symmetric.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
First, $(B^T B)^T = B^T (B^T)^T = B^T B$ (symmetric). Second, for any $\mathbf{x} \in \mathbb{R}^n$, $\mathbf{x}^T (B^T B)\mathbf{x} = (B\mathbf{x})^T (B\mathbf{x}) = \|B\mathbf{x}\|_2^2 \ge 0$. Thus all eigenvalues of $B^T B$ are $\ge 0$ ($M \succeq 0$). It is strictly $M \succ 0$ iff $B$ has full column rank.

</details>

---

### Question 5
In **PCA**, why must the data matrix $X$ be **mean-centered** ($\bar{\mathbf{x}} = \mathbf{0}$) before computing the eigenvectors of $X^T X$?
- (A) Otherwise $X^T X$ is not symmetric.
- (B) Otherwise $X^T X$ measures second moments about the origin rather than covariance, pulling the top eigenvector toward the data mean instead of the axis of maximum variance.
- (C) Otherwise the eigenvalues can become negative.
- (D) Otherwise eigenvectors are not orthogonal.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
$\text{Cov}(X) = \frac{1}{N}(X - \bar{\mathbf{x}})^T(X - \bar{\mathbf{x}})$. Without subtracting $\bar{\mathbf{x}}$, $\frac{1}{N}X^T X = \Sigma + \bar{\mathbf{x}}\bar{\mathbf{x}}^T$, so if the mean $\|\bar{\mathbf{x}}\|$ is large, the top eigenvector aligns with $\bar{\mathbf{x}}$ rather than the variance structure.

</details>

---

### Question 6
If $A = Q \Lambda Q^T$ is symmetric positive definite with eigenvalues $\lambda_1, \dots, \lambda_n > 0$, what are the eigenvalues of $A^{-1}$ and $A^3$?
- (A) $A^{-1}$: $1/\lambda_i$; $A^3$: $\lambda_i^3$ (with the *exact same* eigenvectors $Q$)
- (B) $A^{-1}$: $-\lambda_i$; $A^3$: $3\lambda_i$
- (C) $A^{-1}$: $1/\lambda_i$ with eigenvectors $Q^T$
- (D) $A^{-1}$ does not share eigenvectors with $A$.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(A)**

**Step-by-Step Explanation:**
Since $Q$ is orthogonal ($Q^{-1} = Q^T$):

$$
A^{-1} = (Q\Lambda Q^T)^{-1} = (Q^T)^{-1}\Lambda^{-1} Q^{-1} = Q \Lambda^{-1} Q^T
$$

$$
A^3 = (Q\Lambda Q^T)(Q\Lambda Q^T)(Q\Lambda Q^T) = Q \Lambda^3 Q^T
$$

Thus both $A^{-1}$ and $A^3$ share the exact same eigenbasis $Q$, with eigenvalues $\lambda_i^{-1}$ and $\lambda_i^3$ respectively.

</details>
