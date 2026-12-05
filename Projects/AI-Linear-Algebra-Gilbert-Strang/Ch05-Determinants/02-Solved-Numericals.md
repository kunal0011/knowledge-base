# Chapter 5: Solved Numericals (All Problem Varieties)

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch05_determinants.py](ch05_determinants.py)

---

### Type 1: Determinant via Elimination (Pivot Product)
**Problem:** Compute $\det(A)$ for $A = \begin{bmatrix} 1 & 2 & 3 \\ 2 & 6 & 7 \\ 3 & 8 & 12 \end{bmatrix}$.

**Solution:**
1. $R_2 \leftarrow R_2 - 2R_1$: $[0, 2, 1]$
2. $R_3 \leftarrow R_3 - 3R_1$: $[0, 2, 3]$
3. $R_3 \leftarrow R_3 - R_2$: $[0, 0, 2]$
No row swaps were used; pivots are $1, 2, 2$. Thus $\det(A) = 1 \cdot 2 \cdot 2 = 4$.

---

### Type 2: Big Formula & Sparse / Permutation Matrix Determinant
**Problem:** Compute $\det(A)$ for $A = \begin{bmatrix} 0 & 0 & 3 & 0 \\ 0 & 2 & 0 & 0 \\ 5 & 0 & 0 & 0 \\ 0 & 0 & 0 & 4 \end{bmatrix}$.

**Solution:**
Only one permutation selects nonzero entries: $(1,3), (2,2), (3,1), (4,4)$, which swaps rows $1 \leftrightarrow 3$ (1 swap $\implies \det P = -1$).
Thus $\det(A) = (-1) \cdot 3 \cdot 2 \cdot 5 \cdot 4 = -120$.

---

### Type 3: Cofactor Expansion & Adjugate Inverse $A^{-1} = C^\top / \det(A)$
**Problem:** Find $A^{-1}$ for $A = \begin{bmatrix} 2 & 1 & 0 \\ 0 & 3 & 1 \\ 1 & 0 & 2 \end{bmatrix}$ using cofactors.

**Solution:**
1. Expand along row 1: $\det(A) = 2(6 - 0) - 1(0 - 1) + 0 = 12 + 1 = 13$.
2. Compute cofactor matrix $C$ ($C_{ij} = (-1)^{i+j}\det M_{ij}$):
   - Row 1: $C_{11} = +6$, $C_{12} = -(0 - 1) = +1$, $C_{13} = +(0 - 3) = -3$.
   - Row 2: $C_{21} = -(2 - 0) = -2$, $C_{22} = +(4 - 0) = 4$, $C_{23} = -(0 - 1) = +1$.
   - Row 3: $C_{31} = +(1 - 0) = 1$, $C_{32} = -(2 - 0) = -2$, $C_{33} = +(6 - 0) = 6$.
3. Transpose $C$ and divide by $13$:

$$
A^{-1} = \frac{1}{13} \begin{bmatrix} 6 & -2 & 1 \\ 1 & 4 & -2 \\ -3 & 1 & 6 \end{bmatrix}
$$

---

### Type 4: Cramer's Rule
**Problem:** Solve $\begin{bmatrix} 3 & 1 \\ 2 & 4 \end{bmatrix} \begin{bmatrix} x_1 \\ x_2 \end{bmatrix} = \begin{bmatrix} 5 \\ 10 \end{bmatrix}$ by Cramer's Rule.

**Solution:**
- $\det(A) = 3(4) - 1(2) = 10$.
- $x_1 = \frac{\det \begin{bmatrix} 5 & 1 \\ 10 & 4 \end{bmatrix}}{10} = \frac{20 - 10}{10} = 1$.
- $x_2 = \frac{\det \begin{bmatrix} 3 & 5 \\ 2 & 10 \end{bmatrix}}{10} = \frac{30 - 10}{10} = 2$.

---

### Type 5: Volume of Parallelepiped & Triangle Area
**Problem:** Find the volume of the parallelepiped spanned by $v_1 = [2, 1, 0]^\top, v_2 = [1, 3, 1]^\top, v_3 = [0, 1, 2]^\top$, and the area of the 2D triangle with vertices $(0, 0), (4, 1), (2, 5)$.

**Solution:**
- Parallelepiped volume: $|\det([v_1 \mid v_2 \mid v_3])| = \left|\det \begin{bmatrix} 2 & 1 & 0 \\ 1 & 3 & 1 \\ 0 & 1 & 2 \end{bmatrix}\right| = |2(6 - 1) - 1(2 - 0)| = |10 - 2| = 8$.
- Triangle area: $\frac{1}{2} \left|\det \begin{bmatrix} 4 & 2 \\ 1 & 5 \end{bmatrix}\right| = \frac{1}{2} |20 - 2| = 9$.
