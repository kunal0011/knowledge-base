# Chapter 10: Solved Numericals

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch10_equality.py](ch10_equality.py)

---

### Type 1: Solving the KKT Newton System for Equality-Constrained QP
**Problem:** Minimize $f(x_1, x_2) = \frac{1}{2}(x_1^2 + 2x_2^2) - 4x_1 - 2x_2$ subject to $x_1 + x_2 = 3$ via 1 KKT Newton step from feasible $x^{(0)} = [3, 0]^\top$.

**Solution:**
- $\nabla f(x^{(0)}) = [3 - 4, \; 0 - 2]^\top = [-1, -2]^\top$, $H = \nabla^2 f = \begin{bmatrix} 1 & 0 \\ 0 & 2 \end{bmatrix}$, $A = \begin{bmatrix} 1 & 1 \end{bmatrix}$.
- KKT system:

$$
\begin{bmatrix} 1 & 0 & 1 \\ 0 & 2 & 1 \\ 1 & 1 & 0 \end{bmatrix} \begin{bmatrix} v_1 \\ v_2 \\ w \end{bmatrix} = \begin{bmatrix} 1 \\ 2 \\ 0 \end{bmatrix}
$$

- Solve: $v_1 = 1 - w$, $v_2 = 1 - \frac{w}{2}$, and $v_1 + v_2 = 0 \implies 2 - \frac{3}{2}w = 0 \implies w = \frac{4}{3}$.
- Thus $v_1 = -\frac{1}{3}$, $v_2 = \frac{1}{3}$, so $x^* = [3 - \frac{1}{3}, \; 0 + \frac{1}{3}]^\top = [8/3, \; 1/3]^\top$ (**exact optimum in 1 step!**).
