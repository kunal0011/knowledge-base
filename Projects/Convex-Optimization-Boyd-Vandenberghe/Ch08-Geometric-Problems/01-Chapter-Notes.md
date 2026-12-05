# Chapter 8: Geometric Problems

> **Reference:** Boyd & Vandenberghe, *Convex Optimization*, Ch. 8  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch08_geometry.py](ch08_geometry.py)

---

## 8.1 Projection onto a Convex Set

The Euclidean projection of $x_0$ onto a closed convex set $C$ is:

$$
\Pi_C(x_0) = \arg\min_{x \in C} \|x - x_0\|_2^2
$$

Because $\|x - x_0\|_2^2$ is **strictly convex**, $\Pi_C(x_0)$ is **always unique**!
- **Hyperplane $C = \{x : a^\top x = b\}$:** $\Pi_C(x_0) = x_0 + \frac{b - a^\top x_0}{\|a\|_2^2} a$.
- **Halfspace $C = \{x : a^\top x \le b\}$:** Same formula if $a^\top x_0 > b$; otherwise $x_0$ itself!
- **Box $[l, u]$:** Elementwise clamping $\Pi_C(x_0)_i = \min(\max(x_{0,i}, l_i), u_i)$.
- **Nonexpansive Property:** $\|\Pi_C(x) - \Pi_C(y)\|_2 \le \|x - y\|_2$ (projections never stretch distances!).

---

## 8.2 Distance Between Polyhedra & Support Vector Machines (SVMs)

Finding a hyperplane $a^\top x = b$ separating two point clouds $\{x_1, \dots, x_N\}$ and $\{y_1, \dots, y_M\}$ with **maximum margin** $\frac{2}{\|a\|_2}$ is a **Convex QP**:

$$
\min_{a, b} \; \frac{1}{2}\|a\|_2^2 \quad \text{s.t.} \quad a^\top x_i - b \ge 1, \quad a^\top y_j - b \le -1
$$

Geometrically, the maximum-margin hyperplane is the perpendicular bisector of the **shortest segment** connecting the convex hulls $\operatorname{conv}(x_1, \dots, x_N)$ and $\operatorname{conv}(y_1, \dots, y_M)$!

---

## 8.3 Minimum Volume Enclosing Ellipsoid (Löwner–John)

Parameterize an ellipsoid as $\mathcal{E} = \{x : \|A x + b\|_2 \le 1\}$ with $A \succ 0$. Its volume is proportional to $\det(A^{-1})$, so minimizing volume over all data points $x_1, \dots, x_m$ is a **convex** problem:

$$
\min_{A \succ 0, \, b} \; -\log \det(A) \quad \text{s.t.} \quad \|A x_i + b\|_2 \le 1, \; i = 1, \dots, m
$$

---

## 8.4 Step-by-Step "Trivial" Details Explained

- **Why is projecting onto a hyperplane $a^\top x = b$ equal to $x_0 + \frac{b - a^\top x_0}{\|a\|_2^2} a$?**
  To move from $x_0$ to the closest point on the flat wall $a^\top x = b$, you must walk **perpendicular** to the wall (along normal $a$): $x^* = x_0 + t a$. Plug into $a^\top x^* = b$: $a^\top x_0 + t (a^\top a) = b \implies t = \frac{b - a^\top x_0}{\|a\|_2^2}$!
