# Chapter 3: Solved Numericals (All Problem Varieties)

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch03_subspaces.py](ch03_subspaces.py)

---

### Type 1: Nullspace $N(A)$ and Special Solutions via RREF
**Problem:** Find a basis for $N(A)$ for $A = \begin{bmatrix} 1 & 2 & 2 & 2 \\ 2 & 4 & 6 & 8 \\ 3 & 6 & 8 & 10 \end{bmatrix}$.

**Solution:**
1. Row-reduce:
   - $R_2 \leftarrow R_2 - 2R_1 = [0, 0, 2, 4]$; $R_3 \leftarrow R_3 - 3R_1 = [0, 0, 2, 4]$.
   - $R_3 \leftarrow R_3 - R_2 = [0, 0, 0, 0]$; divide $R_2$ by $2$: $[0, 0, 1, 2]$.
   - $R_1 \leftarrow R_1 - 2R_2 = [1, 2, 0, -2]$.

$$
R = \begin{bmatrix} 1 & 2 & 0 & -2 \\ 0 & 0 & 1 & 2 \\ 0 & 0 & 0 & 0 \end{bmatrix}
$$

2. Pivots are in columns $1, 3$ ($r = 2$); free variables are $x_2, x_4$.
3. **Special solutions:**
   - Set $x_2 = 1, x_4 = 0 \implies x_1 = -2, x_3 = 0 \implies s_1 = [-2, 1, 0, 0]^\top$.
   - Set $x_2 = 0, x_4 = 1 \implies x_1 = 2, x_3 = -2 \implies s_2 = [2, 0, -2, 1]^\top$.

---

### Type 2: Complete Solution $x = x_p + x_n$ and Solvability Condition
**Problem:** Using $A$ from Type 1, solve $Ax = b$ for $b = [1, 5, 6]^\top$, and state the condition on $(b_1, b_2, b_3)$ for $Ax = b$ to be solvable.

**Solution:**
Reduce $[A \mid b]$ with the exact same operations:
- $R_2 \leftarrow R_2 - 2R_1$: $[0, 0, 2, 4 \mid 5 - 2(1)] = [0, 0, 2, 4 \mid 3]$
- $R_3 \leftarrow R_3 - 3R_1$: $[0, 0, 2, 4 \mid 6 - 3(1)] = [0, 0, 2, 4 \mid 3]$
- $R_3 \leftarrow R_3 - R_2$: $[0, 0, 0, 0 \mid 0]$ (consistent!).
- Divide $R_2$ by $2$ ($\to [0, 0, 1, 2 \mid 3/2]$), then $R_1 \leftarrow R_1 - 2R_2$ ($\to [1, 2, 0, -2 \mid -2]$).
- **Particular solution** (free $x_2 = x_4 = 0$): $x_p = [-2, 0, 3/2, 0]^\top$.
- **Complete solution:** $x = \begin{bmatrix} -2 \\ 0 \\ 3/2 \\ 0 \end{bmatrix} + c_1 \begin{bmatrix} -2 \\ 1 \\ 0 \\ 0 \end{bmatrix} + c_2 \begin{bmatrix} 2 \\ 0 \\ -2 \\ 1 \end{bmatrix}$.
- **Solvability condition:** $b_3 - b_1 - b_2 = 0$ (equivalently $b_1 + b_2 = b_3$, since row 3 of $A$ equals row 1 + row 2!).

---

### Type 3: Bases & Dimensions of All Four Fundamental Subspaces
**Problem:** List bases and dimensions for $C(A), N(A), C(A^\top), N(A^\top)$ for $A$ in Type 1 ($3 \times 4$, $r = 2$).

**Solution:**
1. **$C(A) \subseteq \mathbb{R}^3$ ($\dim = 2$):** Pivot columns $1$ and $3$ of **original $A$**: $\left\{ \begin{bmatrix} 1 \\ 2 \\ 3 \end{bmatrix}, \begin{bmatrix} 2 \\ 6 \\ 8 \end{bmatrix} \right\}$.
2. **$N(A) \subseteq \mathbb{R}^4$ ($\dim = 2$):** Special solutions $\{s_1, s_2\} = \left\{ \begin{bmatrix} -2 \\ 1 \\ 0 \\ 0 \end{bmatrix}, \begin{bmatrix} 2 \\ 0 \\ -2 \\ 1 \end{bmatrix} \right\}$.
3. **$C(A^\top) \subseteq \mathbb{R}^4$ ($\dim = 2$):** Nonzero rows of $R$: $\left\{ \begin{bmatrix} 1 \\ 2 \\ 0 \\ -2 \end{bmatrix}, \begin{bmatrix} 0 \\ 0 \\ 1 \\ 2 \end{bmatrix} \right\}$.
4. **$N(A^\top) \subseteq \mathbb{R}^3$ ($\dim = 1$):** From $R_3 - R_2 - R_1 = 0$, the left nullspace vector is $y = \begin{bmatrix} -1 \\ -1 \\ 1 \end{bmatrix}$ (check: $y^\top A = 0$).

---

### Type 4: Rank-1 Matrix Construction & Subspaces
**Problem:** Factor $A = \begin{bmatrix} 2 & 6 & -4 \\ 3 & 9 & -6 \end{bmatrix}$ as $u v^\top$ and find all 4 subspace dimensions.

**Solution:**
$A = \begin{bmatrix} 2 \\ 3 \end{bmatrix} \begin{bmatrix} 1 & 3 & -2 \end{bmatrix} = u v^\top$.
Here $r = 1$, $m = 2$, $n = 3$:
- $\dim C(A) = 1$ (line along $u$), $\dim N(A^\top) = 2 - 1 = 1$ (line along $[3, -2]^\top$).
- $\dim C(A^\top) = 1$ (line along $v$), $\dim N(A) = 3 - 1 = 2$ (plane $x_1 + 3x_2 - 2x_3 = 0$).
