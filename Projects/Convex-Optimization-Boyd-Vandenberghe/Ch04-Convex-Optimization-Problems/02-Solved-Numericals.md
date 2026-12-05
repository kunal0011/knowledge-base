# Chapter 4: Solved Numericals

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch04_problems.py](ch04_problems.py)

---

### Type 1: Optimality Criterion Over Nonnegative Orthant & Simplex
**Problem:** Minimize $f_0(x) = \frac{1}{2}(x_1 - 2)^2 + \frac{1}{2}(x_2 + 1)^2$ subject to $x_1 \ge 0, x_2 \ge 0$. Verify optimality using $\nabla f_0(x^*)^\top (y - x^*) \ge 0$.

**Solution:**
Unconstrained minimum is $(2, -1)$, which violates $x_2 \ge 0$. Closest feasible point is $x^* = [2, 0]^\top$.
- $\nabla f_0(x^*) = [x_1^* - 2, \; x_2^* + 1]^\top = [0, 1]^\top$.
- For **any** feasible $y = [y_1, y_2]^\top$ ($y_1 \ge 0, y_2 \ge 0$):
  $\nabla f_0(x^*)^\top (y - x^*) = 0(y_1 - 2) + 1(y_2 - 0) = y_2 \ge 0$!
Optimality is verified!

---

### Type 2: Converting $\ell_1 / \ell_\infty$ Problems to Linear Programs (Epigraph Trick)
**Problem:** Rewrite $\min_x \|Ax - b\|_\infty$ as a standard Linear Program.

**Solution:**
Introduce a scalar variable $t \in \mathbb{R}$ (**epigraph variable**) representing the max absolute residual:

$$
\min_{x, t} \quad t \quad \text{subject to} \quad -t \mathbf{1} \preceq Ax - b \preceq t \mathbf{1}
$$

All $2m$ inequalities $Ax - b \preceq t\mathbf{1}$ and $-Ax + b \preceq t\mathbf{1}$ are linear in $(x, t)$!
