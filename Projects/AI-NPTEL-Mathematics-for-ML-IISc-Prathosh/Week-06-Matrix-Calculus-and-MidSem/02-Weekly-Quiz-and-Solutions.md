# Week 06: Weekly Quiz & Mid-Sem Review Solutions

> **Topic:** Matrix Calculus, Trace/Log-Det Derivatives, and Weeks 01–06 Synthesis  
> **Instructions:** Solve all 6 questions before expanding the solutions.

---

### Question 1
Using the denominator-layout convention ($\nabla_X f$ has the same shape as $X$), what is $\nabla_X \text{tr}(A X B)$ for constant matrices $A, B$?
- (A) $A B$
- (B) $B A$
- (C) $A^T B^T$
- (D) $B^T A^T$

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(C)**

**Step-by-Step Explanation:**
Taking the differential:

$$
df = \text{tr}(A\, dX\, B) = \text{tr}(B A\, dX) = \text{tr}\big((A^T B^T)^T dX\big)
$$

Comparing with $df = \text{tr}((\nabla_X f)^T dX)$ yields $\nabla_X f = A^T B^T$.

</details>

---

### Question 2
What is the gradient $\nabla_X \log\det(X)$ for an invertible matrix $X \in \mathbb{R}^{n \times n}$?
- (A) $X$
- (B) $X^{-1}$
- (C) $(X^{-1})^T = X^{-T}$
- (D) $\det(X) X^{-1}$

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(C)**

**Step-by-Step Explanation:**
By Jacobi's formula, $d(\log\det X) = \text{tr}(X^{-1} dX) = \text{tr}\big((X^{-T})^T dX\big)$, so $\nabla_X \log\det X = X^{-T}$. (When $X$ is symmetric, $X^{-T} = X^{-1}$.)

</details>

---

### Question 3 (Numerical)
Let $X = \begin{bmatrix} 3 & 1 \\ 0 & 2 \end{bmatrix}$. Compute the $(1, 2)$-entry (row 1, col 2) of $\nabla_X \log\det(X)$.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`0`** (Wait: let's check $X^{-T}$ carefully!)

**Step-by-Step Explanation:**
1. $\det(X) = 3(2) - 1(0) = 6$.
2. Inverse $X^{-1} = \frac{1}{6}\begin{bmatrix} 2 & -1 \\ 0 & 3 \end{bmatrix} = \begin{bmatrix} 1/3 & -1/6 \\ 0 & 1/2 \end{bmatrix}$.
3. Transpose to get $X^{-T}$:

$$
\nabla_X \log\det(X) = X^{-T} = \begin{bmatrix} 1/3 & 0 \\ -1/6 & 1/2 \end{bmatrix}
$$

4. Thus the $(1, 2)$-entry is **`0`**! (Whereas the $(2, 1)$-entry is $-1/6$. This example highlights why remembering the transpose in $X^{-T}$ is critical for asymmetric matrices!)

</details>

---

### Question 4 (Numerical)
Let $\mathbf{a} = [1, 2]^T$ and $\mathbf{b} = [3, -1]^T$. Compute $\nabla_X (\mathbf{a}^T X \mathbf{b})$ for $X \in \mathbb{R}^{2 \times 2}$.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **$\begin{bmatrix} 3 & -1 \\ 6 & -2 \end{bmatrix}$**

**Step-by-Step Explanation:**
Using $\nabla_X (\mathbf{a}^T X \mathbf{b}) = \mathbf{a}\mathbf{b}^T$:

$$
\mathbf{a}\mathbf{b}^T = \begin{bmatrix} 1 \\ 2 \end{bmatrix}\begin{bmatrix} 3 & -1 \end{bmatrix} = \begin{bmatrix} 3 & -1 \\ 6 & -2 \end{bmatrix}
$$

</details>

---

### Question 5 (Mid-Sem Synthesis — Subspaces & SVD)
Suppose $A \in \mathbb{R}^{10 \times 6}$ has $\text{rank}(A) = 4$. Which statement is **FALSE**?
- (A) $\dim \mathcal{N}(A) = 2$
- (B) $\dim \mathcal{N}(A^T) = 6$
- (C) $A$ has exactly $4$ strictly positive singular values.
- (D) $A^T A$ is invertible.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(D)**

**Step-by-Step Explanation:**
- (A) $\dim \mathcal{N}(A) = n - r = 6 - 4 = 2$ (True).
- (B) $\dim \mathcal{N}(A^T) = m - r = 10 - 4 = 6$ (True).
- (C) $\text{rank}(A) = 4 \iff$ 4 positive singular values (True).
- (D) $\text{rank}(A^T A) = \text{rank}(A) = 4 < 6$, so $A^T A \in \mathbb{R}^{6 \times 6}$ is **singular (not invertible)**!

</details>

---

### Question 6 (Mid-Sem Synthesis — Hessians & Projections)
If $P \in \mathbb{R}^{n \times n}$ is an orthogonal projection matrix ($P^2 = P, P^T = P$), what can its eigenvalues be?
- (A) Any real number in $[0, 1]$
- (B) Only $0$ or $1$
- (C) Only $+1$ or $-1$
- (D) Only strictly positive numbers

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
If $P\mathbf{v} = \lambda \mathbf{v}$ ($\mathbf{v} \neq \mathbf{0}$), then $P^2\mathbf{v} = \lambda^2 \mathbf{v}$. Since $P^2 = P$, $\lambda^2 \mathbf{v} = \lambda \mathbf{v} \implies \lambda^2 - \lambda = 0 \implies \lambda \in \{0, 1\}$.

</details>
