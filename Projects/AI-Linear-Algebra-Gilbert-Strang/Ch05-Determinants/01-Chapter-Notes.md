# Chapter 5: Determinants

> **Reference:** Gilbert Strang, *Introduction to Linear Algebra*, Ch. 5 (Sections 5.1–5.3)  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch05_determinants.py](ch05_determinants.py)

---

## 5.1 The Properties of Determinants

### Beginner's Intuition: What Does $\det(A)$ Actually Measure?
Before any algebra, remember what $\det(A)$ **means geometrically**:
> If you take the unit square (in 2D) or unit cube (in 3D) and transform every point by $x \mapsto Ax$, **`|\det(A)|` is the factor by which areas (or volumes) get stretched!**

- If $\det(A) = 0$: the square/cube got squashed flat onto a line or plane (dimension dropped!), which is why **$A$ is singular (not invertible)**.
- If $\det(A) < 0$: the transformation flipped orientation (like a mirror reflection).

### Strang's 3 Defining Rules (and Why All Others Follow)
1. **$\det(I) = 1$:** The identity matrix doesn't stretch the unit cube at all.
2. **Swapping two rows flips the sign of $\det(A)$:** Mirrors orientation.
3. **Linearity in *each row separately*:**
   - Doubling *one* row of a $2 \times 2$ box doubles its area $\implies \det$ doubles! *(Warning: doubling the whole $n \times n$ matrix multiplies $\det$ by $2^n$, NOT $2$!)*
   - Splitting one row as $(r_1 + r_1')$ splits $\det$ into the sum of two determinants.

### Why Elimination Works for Determinants (Properties 4–10)
- Subtracting a multiple of row $j$ from row $i$ leaves $\det(A)$ **completely unchanged** (geometrically, shearing a parallelogram doesn't change its base $\times$ height!).
- Therefore, eliminate $A \to U$! Once triangular, $\det(U) = d_1 d_2 \cdots d_n$ (just multiply the pivots!).
- **Product & Transpose:** $\det(AB) = \det(A)\det(B)$ (stretching volume by $\det B$ then by $\det A$ multiplies the factors) and $\det(A^\top) = \det(A)$.

---

## 5.2 Permutations and Cofactors: Three Ways to Compute $\det(A)$

1. **Pivot Formula (Fastest for $n \ge 4$, $O(n^3)$):** Do elimination $PA = LU$, multiply the pivots, and include $(-1)^{\text{number of row swaps}}$.
2. **The Big Formula ($n!$ terms):** Expand using linearity across every row. You can only pick **one entry from each row and each column** (a permutation!). Each term is $(\pm 1) a_{1,\alpha_1} \cdots a_{n,\alpha_n}$. Great for sparse matrices with many zeros!
3. **Cofactor Expansion (Best for small $n$ or symbolic entries):**
   Group all terms containing $a_{1j}$ along row 1:

$$
\det(A) = a_{11} C_{11} + a_{12} C_{12} + \dots + a_{1n} C_{1n}, \qquad C_{ij} = (-1)^{i+j} \det(M_{ij})
$$

   where $M_{ij}$ is the $(n-1)\times(n-1)$ submatrix after deleting row $i$ and column $j$, and $(-1)^{i+j}$ follows a checkerboard pattern $\begin{smallmatrix} + & - & + \\ - & + & - \\ + & - & + \end{smallmatrix}$.

---

## 5.3 Cramer's Rule, Inverses, and Volumes

- **Cramer's Rule:** To find $x_j$ in $Ax = b$, replace column $j$ of $A$ with $b$ to form $B_j$; then $x_j = \frac{\det(B_j)}{\det(A)}$. *(Why it works: multiplying $A$ by a matrix replacing col $j$ of $I$ with $x$ produces $B_j$ with $\det = x_j \det(A)$!)*
- **Inverse via Cofactors:** $A^{-1} = \frac{C^\top}{\det(A)}$. *(Notice why $A^{-1}$ blows up when $\det(A) \approx 0$!)*
- **Volumes & Cross Product:** The volume of any box with edge vectors $v_1, \dots, v_n$ is $|\det([v_1 \mid \dots \mid v_n])|$, and the area of a triangle with corners $(0,0), v_1, v_2$ is $\frac{1}{2}|\det([v_1 \mid v_2])|$.
