# Chapter 7: Quiz and Full Solutions

---

## Questions

1. **Optimal Step Size for Quadratics:** For $f(x) = \frac{1}{2} x^\top A x$ with $A = \operatorname{diag}(1, 100)$, what is the maximum stable learning rate $\gamma$ for gradient descent, and what is the condition number $\kappa$?
2. **Convexity Proof:** Show that $f(x) = \max_{i=1,\dots,m} (a_i^\top x + b_i)$ (pointwise maximum of affine functions) is convex.
3. **KKT with Multiple Constraints:** Minimize $f(x_1, x_2) = (x_1 - 3)^2 + (x_2 - 2)^2$ subject to $x_1 + x_2 \le 4$, $x_1 \ge 0$, $x_2 \ge 0$. Find $(x_1^*, x_2^*)$ and all KKT multipliers.
4. **Water-Filling (Information Theory / Convex Opt):** Solve $\min_{x \in \mathbb{R}^n} -\sum_{i=1}^n \log(\alpha_i + x_i)$ subject to $x_i \ge 0$ and $\sum_{i=1}^n x_i = 1$ ($\alpha_i > 0$). Express $x_i^*$ in terms of a dual threshold $\nu$.
5. **Legendre-Fenchel Conjugate:** Compute the convex conjugate $f^*(s)$ of $f(x) = e^x$ ($x \in \mathbb{R}$).
6. **Weak Duality Proof:** Prove that for any optimization problem (convex or not), $\sup_{\lambda \ge 0, \nu} \mathfrak{D}(\lambda, \nu) \le \inf_{x \text{ feasible}} f(x)$.

---

## Full Solutions

### 1. Optimal Step Size for Quadratics
Here $\mu = \lambda_{\min}(A) = 1$ and $L = \lambda_{\max}(A) = 100$.
- Condition number: $\kappa = \frac{L}{\mu} = 100$.
- GD update along eigenvector $i$ scales error by $|1 - \gamma \lambda_i|$. Stability requires $|1 - \gamma \cdot 100| < 1 \implies \gamma < \frac{2}{100} = 0.02$.

### 2. Convexity Proof
For any $x, y$ and $\theta \in [0, 1]$:

$$
f(\theta x + (1-\theta)y) = \max_i \big(\theta(a_i^\top x + b_i) + (1-\theta)(a_i^\top y + b_i)\big) \le \theta \max_i (a_i^\top x + b_i) + (1-\theta) \max_i (a_i^\top y + b_i) = \theta f(x) + (1-\theta)f(y)
$$

### 3. KKT with Multiple Constraints
Unconstrained minimum is $(3, 2)$, which violates $x_1 + x_2 \le 4$ ($3 + 2 = 5 > 4$). Since the feasible region is strictly positive near $(2, 2)$, $x_1, x_2 > 0$ at optimum, so multipliers for $-x_1 \le 0$ and $-x_2 \le 0$ are $0$ by complementary slackness.
Lagrangian with active constraint $x_1 + x_2 - 4 \le 0$:

$$
\mathcal{L} = (x_1 - 3)^2 + (x_2 - 2)^2 + \lambda(x_1 + x_2 - 4)
$$

Stationarity: $2(x_1 - 3) + \lambda = 0 \implies x_1 = 3 - \frac{\lambda}{2}$; $2(x_2 - 2) + \lambda = 0 \implies x_2 = 2 - \frac{\lambda}{2}$.
Active constraint: $(3 - \frac{\lambda}{2}) + (2 - \frac{\lambda}{2}) = 4 \implies 5 - \lambda = 4 \implies \lambda^* = 1 > 0$.
Thus $x_1^* = 2.5, \, x_2^* = 1.5$, with multipliers $\lambda_1^* = 1, \lambda_2^* = 0, \lambda_3^* = 0$.

### 4. Water-Filling
Lagrangian: $\mathcal{L}(x, \lambda, \nu) = -\sum_{i=1}^n \log(\alpha_i + x_i) - \sum_{i=1}^n \lambda_i x_i + \nu\left(\sum_{i=1}^n x_i - 1\right)$ with $\lambda_i \ge 0$.
Stationarity: $-\frac{1}{\alpha_i + x_i} - \lambda_i + \nu = 0 \implies \lambda_i = \nu - \frac{1}{\alpha_i + x_i} \ge 0$.
- If $x_i > 0$, complementary slackness gives $\lambda_i = 0 \implies x_i = \frac{1}{\nu} - \alpha_i$ (requires $\frac{1}{\nu} > \alpha_i$).
- If $\frac{1}{\nu} \le \alpha_i$, then $x_i = 0$ and $\lambda_i = \nu - \frac{1}{\alpha_i} \ge 0$.
Hence $x_i^* = \max\!\left(0, \, \frac{1}{\nu} - \alpha_i\right)$, where $\nu$ is chosen so $\sum_i x_i^* = 1$.

### 5. Legendre-Fenchel Conjugate
$f^*(s) = \sup_{x \in \mathbb{R}} (sx - e^x)$.
- If $s < 0$: as $x \to -\infty$, $sx - e^x \to +\infty$, so $f^*(s) = +\infty$.
- If $s = 0$: $\sup_x (-e^x) = 0$.
- If $s > 0$: derivative $s - e^x = 0 \implies x^* = \ln s$, giving $f^*(s) = s \ln s - s$.

### 6. Weak Duality Proof
For any feasible $x$ ($g_i(x) \le 0, h_j(x) = 0$) and any $\lambda \ge 0, \nu$:

$$
\mathfrak{D}(\lambda, \nu) = \inf_{z} \mathcal{L}(z, \lambda, \nu) \le \mathcal{L}(x, \lambda, \nu) = f(x) + \underbrace{\sum_i \lambda_i g_i(x)}_{\le 0} + \underbrace{\sum_j \nu_j h_j(x)}_{= 0} \le f(x)
$$

Taking $\sup_{\lambda \ge 0, \nu}$ on the left and $\inf_{x \text{ feasible}}$ on the right yields weak duality.
