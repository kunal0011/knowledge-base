# Chapter 7: Continuous Optimization, Convexity, and Duality

> **Reference:** Deisenroth, Faisal, Ong — *Mathematics for Machine Learning*, Ch. 7  
> **Companion Lab:** [ch07_optimization.py](ch07_optimization.py) | **Quiz:** [02-Quiz-and-Solutions.md](02-Quiz-and-Solutions.md)

---

## 1. Unconstrained Optimization: Gradient Descent & Momentum

We seek $x^* = \arg\min_{x \in \mathbb{R}^d} f(x)$.
- **Steepest descent step:** $x_{t+1} = x_t - \gamma_t \nabla f(x_t)$.
- **$L$-Smoothness & Step Size:** If $\nabla f$ is $L$-Lipschitz ($\|\nabla f(x) - \nabla f(y)\|_2 \le L \|x - y\|_2$), choosing $\gamma \le \frac{1}{L}$ guarantees monotonic descent:

$$
f(x_{t+1}) \le f(x_t) - \frac{1}{2L} \|\nabla f(x_t)\|_2^2
$$

- **Condition Number $\kappa = \frac{L}{\mu}$:** For $\mu$-strongly convex, $L$-smooth $f$, GD converges linearly at rate $\left(1 - \frac{1}{\kappa}\right)^t$. High $\kappa$ (elongated valleys) causes zig-zagging!
- **Heavy-Ball Momentum:**

$$
v_{t+1} = \beta v_t - \gamma \nabla f(x_t), \qquad x_{t+1} = x_t + v_{t+1}
$$

damps oscillations along high-curvature directions and accelerates along flat directions (Nesterov/Polyak achieves $O((1 - 1/\sqrt{\kappa})^t)$).

---

## 2. Convex Sets, Convex Functions & Jensen's Inequality

- **Convex Set:** $x, y \in \mathcal{C}, \, \theta \in [0, 1] \implies \theta x + (1 - \theta) y \in \mathcal{C}$.
- **Convex Function:** $f(\theta x + (1 - \theta) y) \le \theta f(x) + (1 - \theta) f(y)$.
  - **First-order characterization ($C^1$):** $f(y) \ge f(x) + \nabla f(x)^\top (y - x)$ (tangent lies below graph).
  - **Second-order characterization ($C^2$):** $H_f(x) \succeq 0$ everywhere.
  - **Key property:** Every local minimum of a convex function on a convex set is a **global minimum**.
- **Jensen's Inequality:** For convex $f$ and random variable $X$:

$$
f(\mathbb{E}[X]) \le \mathbb{E}[f(X)]
$$

(Reverses for concave $f$, e.g., $\log(\mathbb{E}[X]) \ge \mathbb{E}[\log X]$, which gives ELBO & $\operatorname{KL}(q \| p) \ge 0$!)

---

## 3. Constrained Optimization, Lagrange Multipliers & KKT

Consider the primal problem:

$$
\min_{x \in \mathbb{R}^d} f(x) \quad \text{s.t.} \quad g_i(x) \le 0 \; (i=1,\dots,m), \quad h_j(x) = 0 \; (j=1,\dots,p)
$$

### Lagrangian & Dual Problem
Introduce multipliers $\lambda \ge 0$ ($\lambda \in \mathbb{R}_{\ge 0}^m$) and $\nu \in \mathbb{R}^p$:

$$
\mathcal{L}(x, \lambda, \nu) = f(x) + \sum_{i=1}^m \lambda_i g_i(x) + \sum_{j=1}^p \nu_j h_j(x)
$$

- **Lagrange Dual Function:** $\mathfrak{D}(\lambda, \nu) = \inf_{x \in \mathbb{R}^d} \mathcal{L}(x, \lambda, \nu)$ (always **concave**, even if $f, g_i, h_j$ are non-convex!).
- **Weak Duality:** $\mathfrak{D}(\lambda, \nu) \le f(x^*)$ always holds.
- **Strong Duality:** $\mathfrak{D}(\lambda^*, \nu^*) = f(x^*)$ holds for convex problems satisfying **Slater's condition** (existence of a strictly feasible interior point $g_i(\tilde{x}) < 0$).

### KKT Conditions (Necessary; Sufficient for Convex Problems)
1. **Primal feasibility:** $g_i(x^*) \le 0$, $h_j(x^*) = 0$
2. **Dual feasibility:** $\lambda_i^* \ge 0$
3. **Stationarity:** $\nabla_x \mathcal{L}(x^*, \lambda^*, \nu^*) = 0$
4. **Complementary slackness:** $\lambda_i^* g_i(x^*) = 0$ (either constraint is active $g_i(x^*) = 0$ or multiplier $\lambda_i^* = 0$).

### Worked Numerical 1: Constrained Quadratic via KKT
Minimize $f(x_1, x_2) = x_1^2 + x_2^2$ subject to $x_1 + 2x_2 \ge 5$ (i.e., $g(x) = 5 - x_1 - 2x_2 \le 0$).

**Solution:**
Lagrangian: $\mathcal{L}(x, \lambda) = x_1^2 + x_2^2 + \lambda(5 - x_1 - 2x_2)$ with $\lambda \ge 0$.
- **Stationarity:** $2x_1 - \lambda = 0 \implies x_1 = \frac{\lambda}{2}$; $2x_2 - 2\lambda = 0 \implies x_2 = \lambda$.
- **Dual function:** $\mathfrak{D}(\lambda) = \frac{\lambda^2}{4} + \lambda^2 + \lambda(5 - \frac{\lambda}{2} - 2\lambda) = 5\lambda - \frac{5}{4}\lambda^2$.
- **Maximize dual ($\lambda \ge 0$):** $\frac{d\mathfrak{D}}{d\lambda} = 5 - \frac{5}{2}\lambda = 0 \implies \lambda^* = 2 > 0$.
- **Primal recovery:** $x_1^* = 1$, $x_2^* = 2$, $f(x^*) = 1^2 + 2^2 = 5 = \mathfrak{D}(2)$ (strong duality!).

---

## 4. Linear & Quadratic Programs and Legendre-Fenchel Transform

- **Linear Program (LP):** $\min_x c^\top x$ s.t. $Ax \le b$ (optimum lies at a polytope vertex).
- **Quadratic Program (QP):** $\min_x \frac{1}{2} x^\top Q x + c^\top x$ s.t. $Ax \le b$ ($Q \succeq 0$). The dual SVM (Ch. 12) is a convex QP!
- **Legendre-Fenchel Conjugate:**

$$
f^*(s) = \sup_{x \in \operatorname{dom}(f)} \left( \langle s, x \rangle - f(x) \right)
$$

Always convex! Example: for $f(x) = \frac{1}{2}\|x\|_2^2$, $f^*(s) = \frac{1}{2}\|s\|_2^2$; for negative entropy $f(p) = \sum p_i \log p_i$ on the simplex, $f^*(s) = \log \sum_i e^{s_i}$ (log-sum-exp / softmax duality!).

---

## 5. Connections to Production ML & Deep Learning

| Concept | Production ML / DL Application |
| :--- | :--- |
| **Lagrange Multipliers / KKT** | **SVMs, Constrained RL (PPO-Lagrangian) & KL-Constrained Policy Updates (TRPO/GRPO):** Enforcing $\operatorname{KL}(\pi_\theta \| \pi_{\text{ref}}) \le \delta$ via dual multiplier $\beta$. |
| **Smoothness & Conditioning** | **LayerNorm / RMSNorm & Pre-Norm Transformers:** Reduces Hessian condition number $\kappa$, stabilizing SGD/AdamW at large learning rates. |
| **Legendre-Fenchel Conjugate** | **Fenchel-Young Losses & Mirror Descent:** Unifies cross-entropy, sparsemax, and Adam/Lion/Muon preconditioned updates. |
| **Jensen's Inequality** | **ELBO in VAEs & Diffusion Models:** $\log p(x) \ge \mathbb{E}_q[\log p(x, z) - \log q(z)]$. |
