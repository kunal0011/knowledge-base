# Chapter 5: Solved Numericals

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch05_duality.py](ch05_duality.py)

---

### Type 1: Deriving the Dual Problem & Verifying Strong Duality
**Problem:** Solve $\min x_1^2 + x_2^2$ s.t. $x_1 + x_2 \ge 4$ ($f_1(x) = 4 - x_1 - x_2 \le 0$) via its Lagrange Dual.

**Solution:**
1. Lagrangian: $L(x, \lambda) = x_1^2 + x_2^2 + \lambda(4 - x_1 - x_2)$ ($\lambda \ge 0$).
2. Minimize over $x$: $\nabla_x L = [2x_1 - \lambda, 2x_2 - \lambda]^\top = 0 \implies x_1 = x_2 = \frac{\lambda}{2}$.
3. Dual function: $g(\lambda) = \frac{\lambda^2}{4} + \frac{\lambda^2}{4} + \lambda(4 - \lambda) = 4\lambda - \frac{1}{2}\lambda^2$.
4. Maximize $g(\lambda)$ ($\lambda \ge 0$): $g'(\lambda) = 4 - \lambda = 0 \implies \lambda^* = 4$, $d^* = 4(4) - 8 = 8$.
5. Primal recovery: $x_1^* = x_2^* = 2 \implies p^* = 2^2 + 2^2 = 8 = d^*$!

---

### Type 2: LP Duality & Complementary Slackness
**Problem:** Write the dual of $\min c^\top x$ s.t. $Ax = b, \; x \succeq 0$.

**Solution:**
Lagrangian with $\lambda \succeq 0$ (for $-x \preceq 0$) and $\nu$ (for $Ax = b$):

$$
L(x, \lambda, \nu) = c^\top x - \lambda^\top x + \nu^\top (b - Ax) = b^\top \nu + (c - A^\top \nu - \lambda)^\top x
$$

Minimizing over unconstrained $x \in \mathbb{R}^n$ gives $-\infty$ unless the slope $c - A^\top \nu - \lambda = 0$!
Since $\lambda = c - A^\top \nu \succeq 0$, the **Dual LP** is:

$$
\max_\nu \; b^\top \nu \quad \text{subject to} \quad A^\top \nu \preceq c
$$
