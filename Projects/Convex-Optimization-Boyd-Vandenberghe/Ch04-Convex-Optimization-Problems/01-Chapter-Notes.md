# Chapter 4: Convex Optimization Problems

> **Reference:** Boyd & Vandenberghe, *Convex Optimization*, Ch. 4  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch04_problems.py](ch04_problems.py)

---

## 4.1 Standard Convex Optimization Problem & Global Optimality

$$
\begin{aligned}
\min_{x \in \mathbb{R}^n} \quad & f_0(x) \\
\text{subject to} \quad & f_i(x) \le 0, \quad i = 1, \dots, m \\
& A x = b
\end{aligned}
$$

**Three Mandatory Rules for Convexity:**
1. $f_0$ is convex.
2. Inequality constraints $f_i$ are **convex** (and written as $\le 0$).
3. Equality constraints are **affine** ($Ax = b$ — *never* nonlinear like $x_1^2 + x_2^2 = 1$!).

### Fundamental Property: Every Local Minimum Is Global!
Why? Suppose $x$ is locally optimal, and there were some better feasible point $y$ with $f_0(y) < f_0(x)$. Walk a tiny step $\theta$ along the line segment $z = (1 - \theta)x + \theta y$ (still feasible because the feasible set is convex!):
$f_0(z) \le (1-\theta)f_0(x) + \theta f_0(y) < f_0(x)$, contradicting that $x$ was a local minimum!

### Optimality Criterion (Differentiable $f_0$)
A feasible $x^*$ is optimal **if and only if** moving toward *any* other feasible $y$ cannot immediately decrease $f_0$:

$$
\nabla f_0(x^*)^\top (y - x^*) \ge 0 \quad \text{for all feasible } y
$$

---

## 4.2 The Hierarchy of Convex Problems (LP $\subset$ QP $\subset$ QCQP $\subset$ SOCP $\subset$ SDP)

1. **Linear Program (LP):** $\min c^\top x$ s.t. $G x \preceq h, \; A x = b$.
2. **Quadratic Program (QP):** $\min \frac{1}{2} x^\top P x + q^\top x + r$ ($P \succeq 0$) s.t. $G x \preceq h, \; Ax = b$.
3. **Quadratically Constrained QP (QCQP):** Quadratic objective AND quadratic inequality constraints ($P_i \succeq 0$).
4. **Second-Order Cone Program (SOCP):** Constraints of form $\|A_i x + b_i\|_2 \le c_i^\top x + d_i$.
5. **Semidefinite Program (SDP):** $\min c^\top x$ s.t. $x_1 F_1 + \dots + x_n F_n + G \preceq 0$ (Linear Matrix Inequality — LMI!).

---

## 4.3 Step-by-Step "Trivial" Details Explained

- **Why MUST equality constraints be affine ($Ax = b$) for a convex feasible set?**
  An equality $h(x) = 0$ is equivalent to **two** inequalities: $h(x) \le 0$ and $-h(x) \le 0$. For *both* $h$ and $-h$ to be convex, $h$ must be both convex and concave — which **only affine functions** $a^\top x - b$ are!
- **Why does $\nabla f_0(x^*)^\top (y - x^*) \ge 0$ reduce to $\nabla f_0(x^*) = 0$ when unconstrained?**
  When there are no constraints, you can pick $y = x^* - \nabla f_0(x^*)$, giving $-\|\nabla f_0(x^*)\|_2^2 \ge 0 \implies \nabla f_0(x^*) = 0$!
