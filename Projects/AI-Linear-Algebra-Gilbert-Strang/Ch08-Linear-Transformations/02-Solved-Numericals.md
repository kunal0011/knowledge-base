# Chapter 8: Solved Numericals (All Problem Varieties)

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch08_transformations.py](ch08_transformations.py)

---

### Type 1: Matrix of Differentiation $T(p) = dp/dx$ in Polynomial Basis
**Problem:** Let $V = \mathcal{P}_3$ (cubic polynomials, basis $1, x, x^2, x^3$) and $W = \mathcal{P}_2$ (basis $1, x, x^2$). Find the matrix $A$ of $T(p) = dp/dx$.

**Solution:**
- $T(1) = 0 \to [0, 0, 0]^\top$
- $T(x) = 1 \to [1, 0, 0]^\top$
- $T(x^2) = 2x \to [0, 2, 0]^\top$
- $T(x^3) = 3x^2 \to [0, 0, 3]^\top$

$$
A = \begin{bmatrix} 0 & 1 & 0 & 0 \\ 0 & 0 & 2 & 0 \\ 0 & 0 & 0 & 3 \end{bmatrix}
$$

Check on $p(x) = 5 + 2x - 4x^3$ ($c = [5, 2, 0, -4]^\top$): $Ac = [2, 0, -12]^\top \leftrightarrow 2 - 12x^2 = p'(x)$.

---

### Type 2: Change of Basis & Similarity $B = M^{-1} A M$
**Problem:** Standard matrix $A = \begin{bmatrix} 4 & -2 \\ 1 & 1 \end{bmatrix}$. Find $B = M^{-1} A M$ in the basis $v_1 = [2, 1]^\top, v_2 = [1, 1]^\top$.

**Solution:**
- $M = \begin{bmatrix} 2 & 1 \\ 1 & 1 \end{bmatrix}$, $\det(M) = 1 \implies M^{-1} = \begin{bmatrix} 1 & -1 \\ -1 & 2 \end{bmatrix}$.
- $B = \begin{bmatrix} 1 & -1 \\ -1 & 2 \end{bmatrix} \begin{bmatrix} 4 & -2 \\ 1 & 1 \end{bmatrix} \begin{bmatrix} 2 & 1 \\ 1 & 1 \end{bmatrix} = \begin{bmatrix} 3 & -3 \\ -2 & 4 \end{bmatrix} \begin{bmatrix} 2 & 1 \\ 1 & 1 \end{bmatrix} = \begin{bmatrix} 3 & 0 \\ 0 & 2 \end{bmatrix}$.
Notice $\operatorname{tr}(A) = 5 = \operatorname{tr}(B)$ and $\det(A) = 6 = \det(B)$!

---

### Type 3: Pseudoinverse $A^+$ & Minimum-Norm Solution $x^+ = A^+ b$
**Problem:** Find $A^+$ and $x^+ = A^+ b$ for $A = \begin{bmatrix} 2 & 2 \\ 1 & 1 \\ -2 & -2 \end{bmatrix}$ and $b = \begin{bmatrix} 6 \\ 3 \\ 0 \end{bmatrix}$.

**Solution:**
From Ch. 7 Type 2, $A$ has rank 1 with $\sigma_1 = 3\sqrt{2}$, $u_1 = \frac{1}{3}[2, 1, -2]^\top$, $v_1 = \frac{1}{\sqrt{2}}[1, 1]^\top$.
1. $A^+ = \frac{1}{\sigma_1} v_1 u_1^\top = \frac{1}{3\sqrt{2}} \frac{1}{\sqrt{2}} \begin{bmatrix} 1 \\ 1 \end{bmatrix} \frac{1}{3} \begin{bmatrix} 2 & 1 & -2 \end{bmatrix} = \frac{1}{18} \begin{bmatrix} 2 & 1 & -2 \\ 2 & 1 & -2 \end{bmatrix}$.
2. $x^+ = A^+ b = \frac{1}{18} \begin{bmatrix} 2(6) + 1(3) - 2(0) \\ 2(6) + 1(3) - 2(0) \end{bmatrix} = \frac{15}{18} \begin{bmatrix} 1 \\ 1 \end{bmatrix} = \begin{bmatrix} 5/6 \\ 5/6 \end{bmatrix}$.
Notice $x^+$ lies in $C(A^\top) = \operatorname{span}([1, 1]^\top)$ and minimizes $\|Ax - b\|_2$!
