# Chapter 2: Solving Linear Equations

> **Reference:** Gilbert Strang, *Introduction to Linear Algebra*, Ch. 2 (Sections 2.1–2.7)  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch02_elimination.py](ch02_elimination.py)

---

## 2.1 Vectors and Linear Equations: Two Pictures of $Ax = b$

Consider a simple $2 \times 2$ system:

$$
x - 2y = 1, \qquad 3x + 2y = 11
$$

1. **The Row Picture (Intersecting Lines/Planes):**
   - Equation 1 is a line in the $(x, y)$ plane; Equation 2 is another line.
   - They cross at a single point $(x, y) = (3, 1)$ — that intersection is the solution!
   - In 3D, 3 equations give 3 planes: two planes intersect in a line, and the third plane cuts that line at one point.
2. **The Column Picture (Combining Arrows):**
   Rewrite the system as:

$$
x \begin{bmatrix} 1 \\ 3 \end{bmatrix} + y \begin{bmatrix} -2 \\ 2 \end{bmatrix} = \begin{bmatrix} 1 \\ 11 \end{bmatrix}
$$

   Here we ask: *"How many copies of column 1 plus column 2 give $[1, 11]^\top$?"* Answer: $3\begin{bmatrix} 1 \\ 3 \end{bmatrix} + 1\begin{bmatrix} -2 \\ 2 \end{bmatrix} = \begin{bmatrix} 1 \\ 11 \end{bmatrix}$.

> **Why Both Pictures Matter:** The Row Picture explains *parallel planes* (no intersection), while the Column Picture scales effortlessly to 1,000 dimensions and explains *linear independence* and *column space*.

---

## 2.2 The Idea of Elimination

How do we solve a $100 \times 100$ system without guessing? **Gaussian Elimination** systematically removes variables from top to bottom until the matrix is **upper triangular ($U$)**, where the last equation has only 1 unknown!

### Step-by-Step Mechanics
1. **The Pivot:** The first nonzero diagonal entry in the current column. (Never allowed to be $0$!)
2. **The Multiplier:** To zero out entry $(i, j)$ below pivot $p_j$, compute $\ell_{ij} = \frac{\text{entry}_{ij}}{p_j}$ and replace:

$$
\text{Row } i \leftarrow \text{Row } i - \ell_{ij} (\text{Row } j)
$$

3. **Back-Substitution:** Once reduced to $Ux = c$, solve the bottom equation for $x_n$, plug it into row $n-1$ for $x_{n-1}$, and climb up to $x_1$.

### What Can Go Wrong? (Temporary vs. Permanent Failure)
- **Temporary failure (Zero in pivot, nonzero below it):** Simply **swap rows** to bring a nonzero entry into the pivot spot!
- **Permanent failure (Zero in pivot AND all zeros below it):** The matrix is **singular**. Either the right-hand side gives $0 = \text{nonzero}$ (**no solution**) or $0 = 0$ (**infinitely many solutions**).

---

## 2.3 Elimination Using Matrices

Instead of doing row operations by hand in our heads, we can represent **each** elimination step as multiplying on the **left** by an **Elimination Matrix** $E_{ij}$!

For example, to subtract $3 \times (\text{Row } 1)$ from $\text{Row } 2$ in $\mathbb{R}^3$, start with the identity matrix $I$ and put $-3$ in position $(2, 1)$:

$$
E_{21} = \begin{bmatrix} 1 & 0 & 0 \\ -3 & 1 & 0 \\ 0 & 0 & 1 \end{bmatrix}
$$

Why does $E_{21} A$ do this? Because row 2 of $E_{21}$ is $[-3, 1, 0]$, which takes $-3(\text{row } 1 \text{ of } A) + 1(\text{row } 2 \text{ of } A)$!
- **Golden Rule of Matrix Multiplication Order:**
  - **Left multiplication ($EA$)** combines the **rows** of $A$.
  - **Right multiplication ($AE$)** combines the **columns** of $A$.

---

## 2.4 Rules for Matrix Operations

Matrix multiplication $AB$ is defined **only** when $(\text{columns of } A) = (\text{rows of } B)$: $(m \times n) \times (n \times p) = (m \times p)$.
- **Associative:** $(AB)C = A(BC)$ (crucial! Lets us group $E_{32}(E_{31}E_{21} A)$ as $(E_{32}E_{31}E_{21})A$).
- **NOT Commutative:** Usually $AB \neq BA$!
- **Strang's 4th Way to Multiply (Rank-1 Outer Products):**

$$
A B = \sum_{k=1}^n (\text{column } k \text{ of } A) (\text{row } k \text{ of } B)
$$

Each term is an $m \times p$ rank-1 matrix. This is the exact view used in **SVD** and **LoRA**!

---

## 2.5 Inverse Matrices & Gauss-Jordan

A square matrix $A$ is **invertible** if there is a matrix $A^{-1}$ such that $A^{-1} A = I$ and $A A^{-1} = I$.
- **Why $(AB)^{-1} = B^{-1} A^{-1}$ (Reverse Order!):** Think of putting on socks ($B$) then shoes ($A$). To undo it, you must take off shoes ($A^{-1}$) *first*, then socks ($B^{-1}$)! Indeed, $(B^{-1} A^{-1})(AB) = B^{-1} I B = I$.
- **Gauss-Jordan Idea:** Finding $A^{-1}$ means solving $A [x_1 \mid x_2 \mid x_3] = [e_1 \mid e_2 \mid e_3] = I$ all at once. Glue $I$ next to $A$ as $[A \mid I]$ and row-reduce until the left side becomes $I$; the right side automatically becomes $A^{-1}$!

---

## 2.6 Elimination = Factorization: $A = LU$

### Beginner's Intuition: Why Not Just Store $E_{32} E_{31} E_{21}$?
If you multiply elimination matrices $E = E_{32} E_{31} E_{21}$ in the forward direction, the multipliers *mix together* and create messy nonzero entries.
Instead, **reverse the steps** to go from $U$ back to $A$:

$$
A = E_{21}^{-1} E_{31}^{-1} E_{32}^{-1} U = L U
$$

Inverting $E_{ij}$ just flips $-\ell_{ij}$ to $+\ell_{ij}$. And when you multiply $E_{21}^{-1} E_{31}^{-1} E_{32}^{-1}$ in that order, **no mixing happens!** Every multiplier $\ell_{ij}$ drops cleanly into its exact $(i, j)$ slot in $L$:

$$
L = \begin{bmatrix} 1 & 0 & 0 \\ \ell_{21} & 1 & 0 \\ \ell_{31} & \ell_{32} & 1 \end{bmatrix}
$$

**Why is $A = LU$ a superpower in scientific computing?**
Factoring $A = LU$ once costs $\frac{1}{3} n^3$ operations. Then if 1,000 new right-hand sides $b$ arrive, solving $Lc = b$ (forward substitution) and $Ux = c$ (back substitution) costs only $n^2$ per $b$!

---

## 2.7 Transposes and Permutations ($PA = LU$)

- **Transpose ($A^\top$):** Flips rows and columns. Just like inverses, **transpose reverses multiplication order**: $(AB)^\top = B^\top A^\top$.
- **Symmetric Matrices ($A^\top = A$):** If $A$ is symmetric and needs no row swaps, then $A = L D L^\top$ (upper factor is just the transpose of $L$!).
- **Permutation Matrix ($P$):** Reorders rows of $I$. Because swapping rows twice returns $I$ (and general permutations reverse by transposing), every permutation matrix satisfies $P^{-1} = P^\top$.
- **The Complete Factorization:** When elimination needs row swaps to avoid zero pivots, we record all swaps in $P$:

$$
P A = L U
$$
