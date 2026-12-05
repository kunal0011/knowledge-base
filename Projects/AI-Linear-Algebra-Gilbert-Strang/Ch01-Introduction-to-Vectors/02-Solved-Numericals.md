# Chapter 1: Solved Numericals (All Problem Varieties)

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch01_vectors.py](ch01_vectors.py)

---

### Type 1: Linear Combinations & Geometry
**Problem:** Express $b = \begin{bmatrix} 1 \\ 8 \\ 11 \end{bmatrix}$ as a linear combination $c u + d v$ of $u = \begin{bmatrix} 1 \\ 2 \\ 3 \end{bmatrix}$ and $v = \begin{bmatrix} 0 \\ 2 \\ 1 \end{bmatrix}$, or show it is impossible.

**Solution:**
1. From row 1: $1c + 0d = 1 \implies c = 1$.
2. From row 2: $2c + 2d = 8 \implies 2(1) + 2d = 8 \implies d = 3$.
3. Check row 3: $3c + 1d = 3(1) + 1(3) = 6 \neq 11$.
**Conclusion:** **Impossible** — $b$ does not lie in the plane spanned by $u$ and $v$. (If $b_3$ were $6$, then $b = u + 3v$.)

---

### Type 2: Dot Product, Length, Unit Vector & Angle
**Problem:** Given $v = [1, -2, 2]^\top$ and $w = [3, 0, -4]^\top$, find $\|v\|$, $\|w\|$, unit vector $u_v$, $v \cdot w$, and $\cos\theta$.

**Solution:**
- $\|v\| = \sqrt{1^2 + (-2)^2 + 2^2} = \sqrt{9} = 3$.
- $\|w\| = \sqrt{3^2 + 0^2 + (-4)^2} = \sqrt{25} = 5$.
- Unit vector: $u_v = \frac{1}{3}[1, -2, 2]^\top$.
- $v \cdot w = (1)(3) + (-2)(0) + (2)(-4) = 3 - 8 = -5$.
- $\cos\theta = \frac{-5}{3 \times 5} = -\frac{1}{3}$ (obtuse angle, $\theta \approx 109.47^\circ$).

---

### Type 3: Cauchy-Schwarz & Triangle Inequality Verification
**Problem:** Verify both inequalities for $v = [2, 1, -2]^\top$ and $w = [1, 2, 2]^\top$.

**Solution:**
- $\|v\| = \sqrt{4 + 1 + 4} = 3$, $\|w\| = \sqrt{1 + 4 + 4} = 3$.
- $|v \cdot w| = |2 + 2 - 4| = 0 \le 3 \times 3 = 9$ (orthogonal!).
- $v + w = [3, 3, 0]^\top \implies \|v + w\| = \sqrt{18} = 3\sqrt{2} \approx 4.243 \le 3 + 3 = 6$.

---

### Type 4: Column Picture vs. Row Picture of $Ax = b$
**Problem:** Compute $Ax$ using **both** the column picture and row picture for:

$$
A = \begin{bmatrix} 2 & -1 & 0 \\ -1 & 2 & -1 \\ 0 & -1 & 2 \end{bmatrix}, \quad x = \begin{bmatrix} 1 \\ 2 \\ 3 \end{bmatrix}
$$

**Solution:**
- **Column Picture:**

$$
Ax = 1\begin{bmatrix} 2 \\ -1 \\ 0 \end{bmatrix} + 2\begin{bmatrix} -1 \\ 2 \\ -1 \end{bmatrix} + 3\begin{bmatrix} 0 \\ -1 \\ 2 \end{bmatrix} = \begin{bmatrix} 2 - 2 + 0 \\ -1 + 4 - 3 \\ 0 - 2 + 6 \end{bmatrix} = \begin{bmatrix} 0 \\ 0 \\ 4 \end{bmatrix}
$$

- **Row Picture:**
  - Row 1 $\cdot x = 2(1) - 1(2) + 0(3) = 0$
  - Row 2 $\cdot x = -1(1) + 2(2) - 1(3) = 0$
  - Row 3 $\cdot x = 0(1) - 1(2) + 2(3) = 4$

---

### Type 5: Difference Matrix $Ax = b$ and Cumulative Sum Inverse
**Problem:** Solve $Ax = b$ where $A = \begin{bmatrix} 1 & 0 & 0 \\ -1 & 1 & 0 \\ 0 & -1 & 1 \end{bmatrix}$ and $b = \begin{bmatrix} 4 \\ -1 \\ 5 \end{bmatrix}$.

**Solution:**
- $x_1 = b_1 = 4$
- $x_2 - x_1 = -1 \implies x_2 = 4 - 1 = 3$
- $x_3 - x_2 = 5 \implies x_3 = 3 + 5 = 8$
Check via $A^{-1} b$: $\begin{bmatrix} 1 & 0 & 0 \\ 1 & 1 & 0 \\ 1 & 1 & 1 \end{bmatrix} \begin{bmatrix} 4 \\ -1 \\ 5 \end{bmatrix} = \begin{bmatrix} 4 \\ 3 \\ 8 \end{bmatrix}$.
