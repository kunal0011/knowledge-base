# Chapter 10: Equality-Constrained Minimization

> **Reference:** Boyd & Vandenberghe, *Convex Optimization*, Ch. 10  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch10_equality.py](ch10_equality.py)

---

## 10.1 Equality-Constrained Newton's Method (The KKT System)

We want to solve:

$$
\min_x \; f(x) \quad \text{subject to} \quad A x = b \quad (A \in \mathbb{R}^{p \times n})
$$

### Two Approaches
1. **Elimination:** Parameterize all solutions of $Ax = b$ as $x = x_0 + F z$ (where $A x_0 = b$ and columns of $F$ span $N(A)$), then minimize $f(x_0 + F z)$ with **unconstrained** Newton! *(Drawback: can destroy sparsity of $f$!)*
2. **Equality-Constrained Newton (Keeps Sparsity!):** At feasible $x$ ($Ax = b$), replace $f$ with its 2nd-order Taylor bowl and enforce $A(x + v) = b \implies A v = 0$:

$$
\begin{bmatrix} \nabla^2 f(x) & A^\top \\ A & 0 \end{bmatrix} \begin{bmatrix} \Delta x_{\text{nt}} \\ w \end{bmatrix} = \begin{bmatrix} -\nabla f(x) \\ 0 \end{bmatrix}
$$

This symmetric $(n + p) \times (n + p)$ block matrix is the **KKT Matrix**!

---

## 10.2 Infeasible Start Newton Method

What if your initial point $x^{(0)}$ does **not** satisfy $Ax^{(0)} = b$ yet? Simply put the **primal residual** $r_{\text{pri}} = Ax - b$ on the right-hand side:

$$
\begin{bmatrix} \nabla^2 f(x) & A^\top \\ A & 0 \end{bmatrix} \begin{bmatrix} \Delta x_{\text{nt}} \\ \Delta \nu_{\text{nt}} \end{bmatrix} = -\begin{bmatrix} \nabla f(x) + A^\top \nu \\ A x - b \end{bmatrix}
$$

Notice that with step size $t = 1$, $A(x + \Delta x_{\text{nt}}) = b$ in **1 single step**!

---

## 10.3 Step-by-Step "Trivial" Details Explained

- **Where does the KKT linear system $\begin{bmatrix} H & A^\top \\ A & 0 \end{bmatrix} \begin{bmatrix} v \\ w \end{bmatrix} = \begin{bmatrix} -g \\ 0 \end{bmatrix}$ come from?**
  Minimize $\frac{1}{2} v^\top H v + g^\top v$ subject to $A v = 0$. Write its Lagrangian $L(v, w) = \frac{1}{2}v^\top H v + g^\top v + w^\top A v$, and set $\nabla_v L = H v + g + A^\top w = 0$ alongside $Av = 0$!
