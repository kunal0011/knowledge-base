# Chapter 6: Eigenvalues and Eigenvectors

> **Reference:** Gilbert Strang, *Introduction to Linear Algebra*, Ch. 6 (Sections 6.1–6.5)  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch06_eigenvalues.py](ch06_eigenvalues.py)

---

## 6.1 Introduction to Eigenvalues ($Ax = \lambda x$)

### Beginner's Intuition: What Is an Eigenvector?
When a matrix $A$ multiplies almost any vector $x$, it **rotates** $x$ to a new direction *and* stretches it.
An **eigenvector** $x \neq 0$ is a special direction that **never rotates** — $Ax$ stays on the exact same line as $x$, only scaled by a number $\lambda$ (the **eigenvalue**):

$$
A x = \lambda x
$$

### How Do We Find $\lambda$ and $x$?
Move $\lambda x$ to the left: $(A - \lambda I) x = 0$.
We want a **nonzero** vector $x$ in the nullspace of $(A - \lambda I)$, which happens **if and only if** $(A - \lambda I)$ is singular:

$$
\det(A - \lambda I) = 0 \quad (\text{Characteristic Equation})
$$

Once you solve for each $\lambda$, plug it back in and find the nullspace $N(A - \lambda I)$ to get its eigenvector $x$!

> **Two Instant Sanity Checks (Never Skip These!):**
> 1. $\lambda_1 + \dots + \lambda_n = \operatorname{tr}(A)$ (sum of diagonal entries).
> 2. $\lambda_1 \cdots \lambda_n = \det(A)$.

---

## 6.2 Diagonalizing a Matrix ($A = S \Lambda S^{-1}$)

### Why Do We Want $A = S \Lambda S^{-1}$?
Suppose you need to compute $A^{100} u_0$ (like predicting 100 steps of a Markov chain or Fibonacci!). Multiplying $A$ by itself 100 times is painful.
If $A$ has $n$ independent eigenvectors (put them as columns of $S$), then $A S = S \Lambda$, so:

$$
A = S \Lambda S^{-1} \implies A^k = (S \Lambda S^{-1})(S \Lambda S^{-1})\cdots(S \Lambda S^{-1}) = S \Lambda^k S^{-1}
$$

Raising a **diagonal** matrix $\Lambda$ to power $k$ just raises each number $\lambda_i$ to $\lambda_i^k$!
- **What $A^k u_0$ is really doing:** Decompose $u_0 = c_1 x_1 + \dots + c_n x_n$ in the eigenvector basis ($c = S^{-1} u_0$). Then each $A$ just multiplies eigenvector $x_i$ by $\lambda_i$, so $A^k u_0 = c_1 \lambda_1^k x_1 + \dots + c_n \lambda_n^k x_n$!
- **Warning (Defective Matrices):** If an eigenvalue repeats and doesn't have enough independent eigenvectors (like $\begin{bmatrix} 0 & 1 \\ 0 & 0 \end{bmatrix}$), $S^{-1}$ doesn't exist and $A$ cannot be diagonalized.

---

## 6.3 Systems of Differential Equations ($du/dt = Au$) & $e^{At}$

For a 1D ODE $du/dt = a u$, the solution is $u(t) = e^{at} u(0)$.
For a coupled system $\frac{du}{dt} = A u$, plug in an eigenvector guess $u(t) = e^{\lambda t} x$:
- Left side: $\frac{d}{dt}(e^{\lambda t} x) = \lambda e^{\lambda t} x$.
- Right side: $A(e^{\lambda t} x) = e^{\lambda t} (Ax)$.
They match iff $Ax = \lambda x$! Combining all $n$ pure modes gives $u(t) = \sum c_i e^{\lambda_i t} x_i = e^{At} u(0)$, where $e^{At} = S e^{\Lambda t} S^{-1}$.
- **Stability:** $e^{\lambda t} \to 0$ as $t \to \infty$ iff the real part $\operatorname{Re}(\lambda_i) < 0$ for every eigenvalue.

---

## 6.4 Symmetric Matrices & Spectral Theorem ($A = Q \Lambda Q^\top$)

Real **symmetric** matrices ($A = A^\top$) are the "royalty" of linear algebra because **nothing can go wrong**:
1. Every eigenvalue is **real** (no complex numbers!).
2. Eigenvectors for different eigenvalues are automatically **$90^\circ$ orthogonal**.
3. Even if eigenvalues repeat, there is *always* a full orthonormal basis of eigenvectors $Q$ ($Q^{-1} = Q^\top$), giving the **Spectral Theorem**:

$$
A = Q \Lambda Q^\top = \lambda_1 q_1 q_1^\top + \dots + \lambda_n q_n q_n^\top
$$

---

## 6.5 Positive Definite Matrices

### Beginner's Intuition: Bowl-Shaped Energy $x^\top A x > 0$
In 1D calculus, $f(x) = a x^2$ is an upward-pointing bowl with a minimum at $0$ iff $a > 0$.
In $n$ dimensions, the quadratic form $f(x) = x^\top A x$ (for symmetric $A$) is an **upward-pointing bowl** ($x^\top A x > 0$ for every $x \neq 0$) iff $A$ is **Positive Definite**!

Five equivalent ways to test if symmetric $A$ is positive definite:
1. **Energy:** $x^\top A x > 0$ for all $x \neq 0$.
2. **Eigenvalues:** All $\lambda_i > 0$.
3. **Pivots:** All $n$ pivots $d_i > 0$ (no row swaps needed).
4. **Determinants (Sylvester):** All upper-left sub-determinants $\det(A_1), \dots, \det(A_n) > 0$.
5. **Gram / Cholesky:** $A = R^\top R$ for a matrix $R$ with independent columns.
