# Chapter 2: Solved Numericals (All Problem Varieties)

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch02_elimination.py](ch02_elimination.py)

---

### Type 1: Elimination, Back-Substitution & Breakdown Check
**Problem:** Solve $Ax = b$ via Gaussian elimination:

$$
\begin{bmatrix} 2 & 1 & 1 \\ 4 & -6 & 0 \\ -2 & 7 & 2 \end{bmatrix} \begin{bmatrix} x_1 \\ x_2 \\ x_3 \end{bmatrix} = \begin{bmatrix} 5 \\ -2 \\ 9 \end{bmatrix}
$$

**Solution:**
- **Step 1 (Eliminate col 1):** $\ell_{21} = \frac{4}{2} = 2$, $\ell_{31} = \frac{-2}{2} = -1$.
  - $R_2 \leftarrow R_2 - 2R_1$: $[0, -8, -2 \mid -12]$
  - $R_3 \leftarrow R_3 - (-1)R_1$: $[0, 8, 3 \mid 14]$
- **Step 2 (Eliminate col 2):** $\ell_{32} = \frac{8}{-8} = -1$.
  - $R_3 \leftarrow R_3 - (-1)R_2$: $[0, 0, 1 \mid 2]$
- **Step 3 (Back-substitution):**
  - $x_3 = 2$
  - $-8x_2 - 2(2) = -12 \implies -8x_2 = -8 \implies x_2 = 1$
  - $2x_1 + 1 + 2 = 5 \implies x_1 = 1$
**Answer:** $x = [1, 1, 2]^\top$.

---

### Type 2: $A = LU$ and $A = LDU$ Factorization
**Problem:** Using the matrix $A$ from Type 1, write $A = LU$ and $A = LDU$.

**Solution:**
Multipliers were $\ell_{21} = 2$, $\ell_{31} = -1$, $\ell_{32} = -1$, and pivots were $2, -8, 1$:

$$
L = \begin{bmatrix} 1 & 0 & 0 \\ 2 & 1 & 0 \\ -1 & -1 & 1 \end{bmatrix}, \quad
U = \begin{bmatrix} 2 & 1 & 1 \\ 0 & -8 & -2 \\ 0 & 0 & 1 \end{bmatrix}
$$

Factoring out $D = \operatorname{diag}(2, -8, 1)$ from $U$:

$$
A = \begin{bmatrix} 1 & 0 & 0 \\ 2 & 1 & 0 \\ -1 & -1 & 1 \end{bmatrix}
\begin{bmatrix} 2 & 0 & 0 \\ 0 & -8 & 0 \\ 0 & 0 & 1 \end{bmatrix}
\begin{bmatrix} 1 & 1/2 & 1/2 \\ 0 & 1 & 1/4 \\ 0 & 0 & 1 \end{bmatrix}
$$

---

### Type 3: $PA = LU$ With Row Exchange (Zero Pivot)
**Problem:** Factor $PA = LU$ for $A = \begin{bmatrix} 0 & 2 & 3 \\ 2 & 4 & 1 \\ 4 & 10 & 5 \end{bmatrix}$.

**Solution:**
1. Pivot $(1, 1)$ is $0$; swap $R_1 \leftrightarrow R_2$ via $P = \begin{bmatrix} 0 & 1 & 0 \\ 1 & 0 & 0 \\ 0 & 0 & 1 \end{bmatrix}$, giving $PA = \begin{bmatrix} 2 & 4 & 1 \\ 0 & 2 & 3 \\ 4 & 10 & 5 \end{bmatrix}$.
2. Eliminate col 1: $\ell_{21} = 0$, $\ell_{31} = \frac{4}{2} = 2 \implies R_3 \leftarrow [0, 2, 3]$.
3. Eliminate col 2: $\ell_{32} = \frac{2}{2} = 1 \implies R_3 \leftarrow [0, 0, 0]$ (singular!).

$$
P A = \begin{bmatrix} 1 & 0 & 0 \\ 0 & 1 & 0 \\ 2 & 1 & 1 \end{bmatrix} \begin{bmatrix} 2 & 4 & 1 \\ 0 & 2 & 3 \\ 0 & 0 & 0 \end{bmatrix}
$$

---

### Type 4: Gauss-Jordan Inverse $[A \mid I] \to [I \mid A^{-1}]$
**Problem:** Find $A^{-1}$ for $A = \begin{bmatrix} 2 & -1 & 0 \\ -1 & 2 & -1 \\ 0 & -1 & 2 \end{bmatrix}$.

**Solution:**
Augment $[A \mid I]$:
- $R_2 \leftarrow R_2 + \frac{1}{2} R_1$: $[0, 3/2, -1 \mid 1/2, 1, 0]$
- $R_3 \leftarrow R_3 + \frac{2}{3} R_2$: $[0, 0, 4/3 \mid 1/3, 2/3, 1]$
- Scale pivots to $1$ and eliminate upward:

$$
A^{-1} = \frac{1}{4} \begin{bmatrix} 3 & 2 & 1 \\ 2 & 4 & 2 \\ 1 & 2 & 3 \end{bmatrix}
$$

---

### Type 5: Matrix Multiplication as Sum of Rank-1 Outer Products
**Problem:** Compute $AB$ for $A = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}$ and $B = \begin{bmatrix} 5 & 6 \\ 7 & 8 \end{bmatrix}$ via column $\times$ row outer products.

**Solution:**

$$
AB = \begin{bmatrix} 1 \\ 3 \end{bmatrix} \begin{bmatrix} 5 & 6 \end{bmatrix} + \begin{bmatrix} 2 \\ 4 \end{bmatrix} \begin{bmatrix} 7 & 8 \end{bmatrix}
= \begin{bmatrix} 5 & 6 \\ 15 & 18 \end{bmatrix} + \begin{bmatrix} 14 & 16 \\ 28 & 32 \end{bmatrix}
= \begin{bmatrix} 19 & 22 \\ 43 & 50 \end{bmatrix}
$$
