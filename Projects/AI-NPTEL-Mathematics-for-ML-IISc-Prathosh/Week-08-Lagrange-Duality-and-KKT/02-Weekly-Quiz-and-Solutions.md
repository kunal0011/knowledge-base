# Week 08: Weekly Quiz & Detailed Solutions

> **Topic:** Lagrange Duality, Weak/Strong Duality, Slater's Condition, KKT & SVM Dual  
> **Instructions:** Solve all 6 questions before expanding the solutions.

---

### Question 1
Which statement about the **Lagrange Dual Function** $g(\boldsymbol{\lambda}, \boldsymbol{\nu}) = \inf_{\mathbf{x}} \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu})$ is **ALWAYS** true, even when the primal objective $f_0(\mathbf{x})$ and constraints are **non-convex**?
- (A) $g(\boldsymbol{\lambda}, \boldsymbol{\nu})$ is convex.
- (B) $g(\boldsymbol{\lambda}, \boldsymbol{\nu})$ is **concave**, and $g(\boldsymbol{\lambda}, \boldsymbol{\nu}) \le p^*$ for all $\boldsymbol{\lambda} \ge \mathbf{0}$.
- (C) Strong duality $d^* = p^*$ always holds.
- (D) $g(\boldsymbol{\lambda}, \boldsymbol{\nu}) \ge p^*$.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
For each fixed $\mathbf{x}$, $\mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu})$ is an affine function of $(\boldsymbol{\lambda}, \boldsymbol{\nu})$. Taking the pointwise infimum of a family of affine functions **always** yields a **concave** function, regardless of whether the primal is convex. Furthermore, Weak Duality ($d^* \le p^*$) always holds.

</details>

---

### Question 2 (Numerical)
Consider the optimization problem:

$$
\min_{x \in \mathbb{R}} \; (x - 5)^2 \quad \text{subject to} \quad x \le 3
$$

Find the primal optimal $x^*$, the KKT Lagrange multiplier $\lambda^*$, and the optimal objective value $p^*$.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **$x^* = 3$, $\lambda^* = 4$, $p^* = 4$**

**Step-by-Step Explanation:**
Write the constraint as $g(x) = x - 3 \le 0$.
1. Lagrangian: $\mathcal{L}(x, \lambda) = (x - 5)^2 + \lambda(x - 3)$ with $\lambda \ge 0$.
2. Stationarity: $\frac{\partial \mathcal{L}}{\partial x} = 2(x - 5) + \lambda = 0$.
3. Try $\lambda = 0$: $x = 5$, which violates $x \le 3$.
4. Therefore the constraint must be active ($x^* = 3$):

$$
2(3 - 5) + \lambda^* = 0 \implies -4 + \lambda^* = 0 \implies \lambda^* = 4 \ge 0
$$

5. Optimal value: $p^* = (3 - 5)^2 = 4$.

</details>

---

### Question 3
In a Hard-Margin **SVM**, what does the KKT **Complementary Slackness** condition $\alpha_i^*\big(1 - y_i(\mathbf{w}^{*T}\mathbf{x}_i + b^*)\big) = 0$ imply for a training point $\mathbf{x}_i$ that lies strictly *beyond* the margin ($y_i(\mathbf{w}^{*T}\mathbf{x}_i + b^*) > 1$)?
- (A) $\alpha_i^* > 0$
- (B) $\alpha_i^* = 0$ (the point is NOT a support vector and removing it does not change $\mathbf{w}^*$)
- (C) $y_i = 0$
- (D) The point is misclassified.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Since $1 - y_i(\mathbf{w}^{*T}\mathbf{x}_i + b^*) < 0$ (non-zero), the product $\alpha_i^*(\dots) = 0$ forces $\alpha_i^* = 0$. Because $\mathbf{w}^* = \sum_i \alpha_i^* y_i \mathbf{x}_i$, points with $\alpha_i^* = 0$ contribute nothing to the decision boundary!

</details>

---

### Question 4 (Numerical)
In a Soft-Margin SVM with box constraints $0 \le \alpha_i \le C$ where $C = 2.0$, suppose there are 4 training points with labels $y = [+1, +1, -1, -1]$ and dual variables $\alpha_1 = 1.5, \alpha_2 = 0.0, \alpha_3 = 1.0$. Using the KKT stationarity condition $\sum_{i=1}^4 \alpha_i y_i = 0$, what must $\alpha_4$ equal?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`0.5`**

**Step-by-Step Explanation:**

$$
\sum_{i=1}^4 \alpha_i y_i = (1.5)(+1) + (0.0)(+1) + (1.0)(-1) + \alpha_4(-1) = 0
$$

$$
1.5 - 1.0 - \alpha_4 = 0 \implies \alpha_4 = 0.5 \in [0, 2.0]
$$

</details>

---

### Question 5
Under **Slater's Condition**, when is **Strong Duality** ($d^* = p^*$) guaranteed for a convex optimization problem?
- (A) Whenever the objective $f_0$ is linear.
- (B) Whenever there exists at least one **strictly feasible** point $\tilde{\mathbf{x}}$ satisfying $g_i(\tilde{\mathbf{x}}) < 0$ for all non-affine inequality constraints (and $h_j(\tilde{\mathbf{x}}) = 0$).
- (C) Whenever $p^* = 0$.
- (D) Only when there are no equality constraints.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Slater's condition requires a strictly interior point $\tilde{\mathbf{x}}$ in the domain where all non-affine inequality constraints are strictly satisfied ($g_i(\tilde{\mathbf{x}}) < 0$) and affine constraints hold. For convex problems, this guarantees $p^* = d^*$ and attainment of the dual optimum.

</details>

---

### Question 6
In a 2-player / constrained minimization $\min_{\mathbf{x}} f_0(\mathbf{x})$ s.t. $g(\mathbf{x}) \le 0$, why is $p^* = \inf_{\mathbf{x}} \sup_{\lambda \ge 0} \mathcal{L}(\mathbf{x}, \lambda)$?
- (A) Because $\sup_{\lambda \ge 0} \lambda g(\mathbf{x}) = 0$ if $g(\mathbf{x}) \le 0$, and $+\infty$ if $g(\mathbf{x}) > 0$.
- (B) Because $\lambda$ is always equal to $1$.
- (C) Because $\mathcal{L}(\mathbf{x}, \lambda)$ is always zero at the optimum.
- (D) Because $g(\mathbf{x})$ must be linear.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(A)**

**Step-by-Step Explanation:**
If $\mathbf{x}$ violates the constraint ($g(\mathbf{x}) > 0$), pushing $\lambda \to +\infty$ drives $\mathcal{L}(\mathbf{x}, \lambda) = f_0(\mathbf{x}) + \lambda g(\mathbf{x}) \to +\infty$, acting as an infinite barrier! If $\mathbf{x}$ is feasible ($g(\mathbf{x}) \le 0$), the supremum over $\lambda \ge 0$ occurs at $\lambda = 0$, returning $f_0(\mathbf{x})$.

</details>
