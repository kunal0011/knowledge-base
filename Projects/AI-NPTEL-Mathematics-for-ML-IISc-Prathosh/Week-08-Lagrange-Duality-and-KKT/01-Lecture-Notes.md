# Week 08: Lagrange Duality, KKT Conditions, and Support Vector Machines (SVMs)

> **Course:** Mathematics for Machine Learning (IISc Bengaluru — Prof. A. P. Prathosh NPTEL Style)  
> **Prerequisites:** [Week 07: Convexity & Optimization](../Week-07-Convexity-and-Optimization/01-Lecture-Notes.md)  
> **Companion Lab:** [week08_kkt_pytorch.py](week08_kkt_pytorch.py)

---

## 1. Intuition & Motivation (101 Story)

In Week 07, we minimized $f(\mathbf{x})$ freely over all of $\mathbb{R}^n$—where optimality simply meant $\nabla f(\mathbf{x}^*) = \mathbf{0}$.
What happens when there are **constraints**—for example, *"maximize the margin between two classes subject to every training point being at least distance $1$ from the hyperplane"* (SVM), or *"minimize KL divergence subject to probabilities summing to $1$"*?

At a constrained optimum $\mathbf{x}^*$ on the boundary of a fence $g(\mathbf{x}) \le 0$, the gradient $\nabla f(\mathbf{x}^*)$ is **not zero**! Why aren't you sliding downhill? Because the **fence pushes back**!
- **Equality constraint ($h(\mathbf{x}) = 0$):** At the optimum, $\nabla f(\mathbf{x}^*)$ must be parallel to $\nabla h(\mathbf{x}^*)$ (so no tangent step along the fence can reduce $f$).
- **Inequality constraint ($g(\mathbf{x}) \le 0$):** Either you are strictly inside the fence ($g(\mathbf{x}^*) < 0$, so the fence exerts **zero force**, $\lambda^* = 0$), or you are pressed against the fence ($g(\mathbf{x}^*) = 0$) and the fence pushes inward ($\lambda^* \ge 0$). That physical force-balance law is **Complementary Slackness** ($\lambda_i^* g_i(\mathbf{x}^*) = 0$) and the **KKT Conditions**!

---

## 2. Key Idea & Geometric Interpretation

### 2.1 The Lagrangian & Dual Function
Consider the standard constrained optimization problem (**Primal**):

$$
\min_{\mathbf{x}} \; f_0(\mathbf{x}) \quad \text{s.t.} \quad g_i(\mathbf{x}) \le 0 \; (i = 1, \dots, m), \qquad h_j(\mathbf{x}) = 0 \; (j = 1, \dots, p)
$$

Form the **Lagrangian** with dual variables $\boldsymbol{\lambda} \ge \mathbf{0}$ and $\boldsymbol{\nu} \in \mathbb{R}^p$:

$$
\mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu}) = f_0(\mathbf{x}) + \sum_{i=1}^m \lambda_i g_i(\mathbf{x}) + \sum_{j=1}^p \nu_j h_j(\mathbf{x})
$$

Notice that for any feasible $\mathbf{x}$ ($g_i(\mathbf{x}) \le 0, h_j(\mathbf{x}) = 0$) and $\boldsymbol{\lambda} \ge \mathbf{0}$, $\mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu}) \le f_0(\mathbf{x})$!
Therefore, taking the infimum over *all* $\mathbf{x}$ defines the **Lagrange Dual Function**:

$$
g(\boldsymbol{\lambda}, \boldsymbol{\nu}) = \inf_{\mathbf{x}} \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu}) \le p^*
$$

which is **always a concave function** of $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ (even if the primal $f_0, g_i$ are completely non-convex!), because it is the pointwise infimum of affine functions!

### 2.2 Weak vs. Strong Duality & Slater's Condition
- **Weak Duality (Always holds!):** $d^* = \max_{\boldsymbol{\lambda} \ge 0, \boldsymbol{\nu}} g(\boldsymbol{\lambda}, \boldsymbol{\nu}) \le p^*$. The gap $p^* - d^* \ge 0$ is the **duality gap**.
- **Strong Duality ($d^* = p^*$):** Holds for **convex problems** satisfying **Slater's Condition** (there exists a strictly feasible interior point $\tilde{\mathbf{x}}$ with $g_i(\tilde{\mathbf{x}}) < 0$ for all non-affine $g_i$, and $h_j(\tilde{\mathbf{x}}) = 0$).

---

## 3. Mathematical Formulation & Complete Derivations

### 3.1 The Four KKT Conditions
Assuming Strong Duality holds and functions are differentiable, $(\mathbf{x}^*, \boldsymbol{\lambda}^*, \boldsymbol{\nu}^*)$ is primal-dual optimal **if and only if**:
1. **Primal Feasibility:** $g_i(\mathbf{x}^*) \le 0$, $h_j(\mathbf{x}^*) = 0$.
2. **Dual Feasibility:** $\lambda_i^* \ge 0$ for all $i$.
3. **Complementary Slackness:** $\lambda_i^* g_i(\mathbf{x}^*) = 0$ for all $i$ (either constraint is active $g_i = 0$, or multiplier $\lambda_i^* = 0$).
4. **Stationarity:** $\nabla_{\mathbf{x}} \mathcal{L}(\mathbf{x}^*, \boldsymbol{\lambda}^*, \boldsymbol{\nu}^*) = \nabla f_0(\mathbf{x}^*) + \sum_i \lambda_i^* \nabla g_i(\mathbf{x}^*) + \sum_j \nu_j^* \nabla h_j(\mathbf{x}^*) = \mathbf{0}$.

### 3.2 Complete Derivation of the Hard-Margin SVM Dual
Primal SVM problem for separable data $\{(\mathbf{x}_i, y_i)\}_{i=1}^N$ ($y_i \in \{+1, -1\}$):

$$
\min_{\mathbf{w}, b} \; \frac{1}{2}\|\mathbf{w}\|_2^2 \quad \text{s.t.} \quad 1 - y_i(\mathbf{w}^T\mathbf{x}_i + b) \le 0 \quad (i = 1, \dots, N)
$$

1. **Lagrangian** (with $\alpha_i \ge 0$):

$$
\mathcal{L}(\mathbf{w}, b, \boldsymbol{\alpha}) = \frac{1}{2}\|\mathbf{w}\|_2^2 + \sum_{i=1}^N \alpha_i \big(1 - y_i(\mathbf{w}^T\mathbf{x}_i + b)\big)
$$

2. **Stationarity** (set $\nabla_{\mathbf{w}}\mathcal{L} = \mathbf{0}$ and $\frac{\partial \mathcal{L}}{\partial b} = 0$):

$$
\nabla_{\mathbf{w}} \mathcal{L} = \mathbf{w} - \sum_{i=1}^N \alpha_i y_i \mathbf{x}_i = \mathbf{0} \implies \mathbf{w}^* = \sum_{i=1}^N \alpha_i y_i \mathbf{x}_i
$$

$$
\frac{\partial \mathcal{L}}{\partial b} = -\sum_{i=1}^N \alpha_i y_i = 0 \implies \sum_{i=1}^N \alpha_i y_i = 0
$$

3. **Substitute $\mathbf{w}^*$ and $\sum \alpha_i y_i = 0$ back into $\mathcal{L}$** to get the **Dual Problem**:

$$
\max_{\boldsymbol{\alpha} \ge \mathbf{0}} \; \sum_{i=1}^N \alpha_i - \frac{1}{2}\sum_{i=1}^N \sum_{j=1}^N \alpha_i \alpha_j y_i y_j (\mathbf{x}_i^T \mathbf{x}_j) \quad \text{s.t.} \quad \sum_{i=1}^N \alpha_i y_i = 0
$$

4. **Complementary Slackness reveals Support Vectors:**

$$
\alpha_i^* \big(1 - y_i(\mathbf{w}^{*T}\mathbf{x}_i + b^*)\big) = 0
$$

   - For points strictly outside the margin ($y_i(\mathbf{w}^{*T}\mathbf{x}_i + b^*) > 1$), $\alpha_i^* = 0$ (they play **zero** role in $\mathbf{w}^*$!).
   - Only points **on the margin** ($y_i(\mathbf{w}^{*T}\mathbf{x}_i + b^*) = 1$) can have $\alpha_i^* > 0$—the **Support Vectors**!
   - And because $\mathbf{x}_i$ only appears inside dot products $\mathbf{x}_i^T \mathbf{x}_j$, we can replace $\mathbf{x}_i^T \mathbf{x}_j$ with any PSD kernel $K(\mathbf{x}_i, \mathbf{x}_j)$ (**Kernel Trick**)!

---

## 4. Research Context & Landmark References

| Reference | Authors / Year | Relevance to ML |
| :--- | :--- | :--- |
| **Nonlinear Programming (KKT)** | Karush (1939); Kuhn & Tucker (1951) | Necessary & sufficient optimality conditions for constrained convex optimization. |
| **Support-Vector Networks** | Cortes & Vapnik (1995) | Applied Lagrange duality & KKT complementary slackness to invent Soft-Margin SVMs. |

---

## 5. Worked Numericals

### Numerical 1: Solving a 1D Constrained Quadratic via KKT
Minimize $f(x) = (x - 4)^2$ subject to $x \le 2$ (i.e., $g(x) = x - 2 \le 0$). Find $x^*$ and $\lambda^*$.

**Solution:**
1. $\mathcal{L}(x, \lambda) = (x - 4)^2 + \lambda(x - 2)$ with $\lambda \ge 0$.
2. Stationarity: $2(x - 4) + \lambda = 0 \implies x = 4 - \lambda/2$.
3. Case analysis via Complementary Slackness $\lambda(x - 2) = 0$:
   - If $\lambda = 0$: $x = 4$, which violates $x \le 2$ (infeasible!).
   - If $x = 2$ (active): $2(2 - 4) + \lambda = 0 \implies \lambda^* = 4 \ge 0$ (dual feasible!).
Thus $x^* = 2, \lambda^* = 4$, and $p^* = f(2) = 4$.

### Numerical 2: Water-Filling / Simplex Projection Intuition
Minimize $\frac{1}{2}\sum_{i=1}^3 x_i^2$ subject to $\sum_{i=1}^3 x_i = 1$ and $x_i \ge 0$. By symmetry, all $x_i^* = 1/3$ ($\nu^* = -1/3, \lambda_i^* = 0$).

---

### Numerical 3: SVM Margin Width & Dual Objective Value

In a 2D Hard-Margin SVM with 2 support vectors $\mathbf{x}_1 = [1, 0]^T (y_1=+1)$ and $\mathbf{x}_2 = [-1, 0]^T (y_2=-1)$, find $\mathbf{w}^*$, margin width $\frac{2}{\|\mathbf{w}^*\|_2}$, and dual $\alpha_1^*, \alpha_2^*$.

**Solution:**
1. By symmetry, $\mathbf{w}^* = [1, 0]^T, b^* = 0$, margin width $= \frac{2}{\| \mathbf{w}^* \|_2} = \mathbf{2.0}$.
2. Stationarity: $\alpha_1 - \alpha_2 = 0$ and $\mathbf{w}^* = \alpha_1[1,0]^T - \alpha_2[-1,0]^T = [2\alpha_1, 0]^T = [1, 0]^T \implies \alpha_1^* = \alpha_2^* = \mathbf{0.5}$.
3. Primal $= \frac{1}{2}\|\mathbf{w}^*\|_2^2 = 0.5$; Dual $= \sum \alpha_i - \frac{1}{2}\|\mathbf{w}^*\|_2^2 = 1.0 - 0.5 = \mathbf{0.5}$ (Strong Duality: $p^* = d^*$!).

### Numerical 4: Active vs. Inactive Constraint Check

Minimize $f(x) = x^2$ subject to $x \ge -1$ (so $g(x) = -x - 1 \le 0$). Trying $\lambda = 0$ gives $2x = 0 \implies x^* = 0$. Check $g(0) = -1 < 0$ (feasible & inactive, $\lambda^* = 0$, complementary slackness $0 \cdot (-1) = 0$ satisfied!).

---

## 6. Common Pitfalls & Summary Checklist

- **Pitfall 1 — Sign of Dual Multiplier $\lambda_i$:** For constraints written as $g_i(\mathbf{x}) \le 0$ in a *minimization* problem with $\mathcal{L} = f_0 + \sum \lambda_i g_i$, we **must** have $\lambda_i \ge 0$. Flipping $g_i$ to $\ge 0$ flips the sign!
- **Pitfall 2 — KKT Without Strong Duality:** For non-convex problems with zero Slater interior, KKT is necessary (under constraint qualification) but *not* sufficient for global optimality.

**Checklist:**
- [ ] State all 4 KKT conditions and explain complementary slackness geometrically.
- [ ] Derive the SVM dual problem and show why non-support vectors have $\alpha_i^* = 0$.
- [ ] Run [week08_kkt_pytorch.py](week08_kkt_pytorch.py) to verify KKT residuals and SVM dual optimization.
