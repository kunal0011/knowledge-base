# Chapter 4: Solved Numericals (All Problem Varieties)

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch04_orthogonality.py](ch04_orthogonality.py)

---

### Type 1: Projection onto a Line & Projection Matrix $P$
**Problem:** Project $b = [1, 2, 2]^\top$ onto the line through $a = [1, 1, 1]^\top$, find $P$, and verify $P^2 = P$.

**Solution:**
- $\hat{x} = \frac{a^\top b}{a^\top a} = \frac{1 + 2 + 2}{1 + 1 + 1} = \frac{5}{3}$.
- $p = \frac{5}{3} [1, 1, 1]^\top$, error $e = b - p = [-2/3, 1/3, 1/3]^\top$ (check: $a^\top e = 0$).
- $P = \frac{a a^\top}{a^\top a} = \frac{1}{3} \begin{bmatrix} 1 & 1 & 1 \\ 1 & 1 & 1 \\ 1 & 1 & 1 \end{bmatrix}$. Clearly $P^2 = \frac{1}{9}(3 \cdot \mathbf{1}\mathbf{1}^\top) = P$.

---

### Type 2: Least Squares Line Fit ($y = C + Dt$)
**Problem:** Fit the best line $y = C + Dt$ to points $(0, 1), (1, 1), (2, 3)$ and compute the minimum error $\|e\|^2$.

**Solution:**
Design matrix and RHS:

$$
A = \begin{bmatrix} 1 & 0 \\ 1 & 1 \\ 1 & 2 \end{bmatrix}, \quad b = \begin{bmatrix} 1 \\ 1 \\ 3 \end{bmatrix}
$$

- $A^\top A = \begin{bmatrix} 3 & 3 \\ 3 & 5 \end{bmatrix}$, $A^\top b = \begin{bmatrix} 5 \\ 7 \end{bmatrix}$.
- Solve $\begin{bmatrix} 3 & 3 \\ 3 & 5 \end{bmatrix} \begin{bmatrix} \hat{C} \\ \hat{D} \end{bmatrix} = \begin{bmatrix} 5 \\ 7 \end{bmatrix}$:
  - Subtract Row 1 from Row 2: $2\hat{D} = 2 \implies \hat{D} = 1$.
  - $3\hat{C} + 3(1) = 5 \implies \hat{C} = \frac{2}{3}$.
- Best line: $y = \frac{2}{3} + t$.
- Projections: $p = [2/3, 5/3, 8/3]^\top$, errors: $e = b - p = [1/3, -2/3, 1/3]^\top$.
- Minimum squared error: $\|e\|^2 = \frac{1}{9} + \frac{4}{9} + \frac{1}{9} = \frac{6}{9} = \frac{2}{3}$.

---

### Type 3: Gram-Schmidt Orthogonalization & $A = QR$
**Problem:** Find $A = QR$ for $A = \begin{bmatrix} 1 & 1 \\ 1 & 0 \\ 0 & 1 \end{bmatrix}$ (columns $a, b$).

**Solution:**
1. $A_{\perp} = [1, 1, 0]^\top$, $\|A_{\perp}\| = \sqrt{2} \implies q_1 = \frac{1}{\sqrt{2}} \begin{bmatrix} 1 \\ 1 \\ 0 \end{bmatrix}$.
2. $q_1^\top b = \frac{1}{\sqrt{2}}(1 + 0 + 0) = \frac{1}{\sqrt{2}}$.
   - $B_{\perp} = b - (q_1^\top b) q_1 = \begin{bmatrix} 1 \\ 0 \\ 1 \end{bmatrix} - \begin{bmatrix} 1/2 \\ 1/2 \\ 0 \end{bmatrix} = \begin{bmatrix} 1/2 \\ -1/2 \\ 1 \end{bmatrix}$.
   - $\|B_{\perp}\| = \sqrt{\frac{1}{4} + \frac{1}{4} + 1} = \sqrt{\frac{3}{2}} = \frac{\sqrt{6}}{2} \implies q_2 = \frac{1}{\sqrt{6}} \begin{bmatrix} 1 \\ -1 \\ 2 \end{bmatrix}$.
3. $R = Q^\top A = \begin{bmatrix} \sqrt{2} & 1/\sqrt{2} \\ 0 & \sqrt{6}/2 \end{bmatrix}$.

---

### Type 4: Least Squares via $R\hat{x} = Q^\top b$
**Problem:** Solve $\min \|Ax - b\|_2$ for $A$ in Type 3 and $b = [2, 0, 2]^\top$ using $QR$.

**Solution:**
- $Q^\top b = \begin{bmatrix} q_1^\top b \\ q_2^\top b \end{bmatrix} = \begin{bmatrix} \sqrt{2} \\ \frac{2 + 4}{\sqrt{6}} \end{bmatrix} = \begin{bmatrix} \sqrt{2} \\ \sqrt{6} \end{bmatrix}$.
- Back-substitute $R\hat{x} = Q^\top b$:
  - $\frac{\sqrt{6}}{2} \hat{x}_2 = \sqrt{6} \implies \hat{x}_2 = 2$.
  - $\sqrt{2}\hat{x}_1 + \frac{1}{\sqrt{2}}(2) = \sqrt{2} \implies \sqrt{2}\hat{x}_1 = 0 \implies \hat{x}_1 = 0$.
- Check: $A\hat{x} = 2[1, 0, 1]^\top = [2, 0, 2]^\top = b$ (exact hit!).
