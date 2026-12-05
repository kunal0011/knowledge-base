# Chapter 3: Convex Functions

> **Reference:** Boyd & Vandenberghe, *Convex Optimization*, Ch. 3  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch03_convex_functions.py](ch03_convex_functions.py)

---

## 3.1 Basic Properties & The Two Calculus Tests

A function $f : \mathbb{R}^n \to \mathbb{R}$ is **convex** if $\operatorname{dom}(f)$ is a convex set and for all $x, y \in \operatorname{dom}(f), \, \theta \in [0, 1]$:

$$
f(\theta x + (1 - \theta) y) \le \theta f(x) + (1 - \theta) f(y)
$$

($f$ is **concave** if $-f$ is convex; **strictly convex** if $<$ holds for $x \neq y, \theta \in (0, 1)$.)

### 1. First-Order Condition (Tangent Lies Below the Graph!)
If $f$ is differentiable, $f$ is convex iff $\operatorname{dom}(f)$ is convex and for all $x, y$:

$$
f(y) \ge f(x) + \nabla f(x)^\top (y - x)
$$

*Instant consequence:* If $\nabla f(x^*) = 0$, then $f(y) \ge f(x^*)$ for **every** $y$ — proving $x^*$ is a **global minimum**!

### 2. Second-Order Condition (Curvature Is Upward!)
If $f$ is twice differentiable, $f$ is convex iff $\operatorname{dom}(f)$ is convex and its Hessian is **positive semidefinite** everywhere:

$$
\nabla^2 f(x) \succeq 0 \quad \text{for all } x \in \operatorname{dom}(f)
$$

*(In 1D: $f''(x) \ge 0$.)*

---

## 3.2 Operations That Preserve Convexity

1. **Nonnegative weighted sum:** $\sum w_i f_i(x)$ ($w_i \ge 0$) is convex.
2. **Affine composition:** $g(x) = f(Ax + b)$ is convex if $f$ is convex.
3. **Pointwise maximum / supremum:** $f(x) = \max_{i} f_i(x)$ (or $\sup_{y \in \mathcal{A}} f(x, y)$) is convex!
4. **Scalar composition $h(g(x))$:** Convex if $g$ is convex, $h$ is convex, and $h$ is **non-decreasing** (e.g. $e^{g(x)}$).
5. **Perspective $g(x, t) = t f(x / t)$ ($t > 0$):** Always convex if $f$ is convex! *(Example: KL divergence $p \log(p / q)$ is the perspective of $p \log p$!)*

---

## 3.3 Conjugate Function ($f^*$) & Log-Concave Functions

- **Fenchel Conjugate:**

$$
f^*(y) = \sup_{x \in \operatorname{dom}(f)} \left( y^\top x - f(x) \right)
$$

  $f^*$ is **always convex** (even if $f$ is NOT convex!), because it is a pointwise supremum of affine functions of $y$!
- **Fenchel's Inequality:** $f(x) + f^*(y) \ge x^\top y$ for all $x, y$.
- **Log-Concave:** $f > 0$ is log-concave if $\log f$ is concave (e.g., **Gaussian, Exponential, Uniform, Beta, Logistic** PDFs!).

---

## 3.4 Step-by-Step "Trivial" Details Explained

- **Why is the Perspective $g(x, t) = t f(x/t)$ so useful in ML?**
  Take $f(u) = u \log u$ ($f''(u) = 1/u > 0$, strictly convex!). Its perspective in $(p, q)$ is $q \cdot \frac{p}{q} \log\frac{p}{q} = p \log\frac{p}{q}$ — proving **KL divergence $D_{\text{KL}}(p \| q) = \sum p_i \log\frac{p_i}{q_i}$ is jointly convex in $(p, q)$** in one line!
- **Why is `log-sum-exp` $f(x) = \log \sum_{i=1}^n e^{x_i}$ convex?**
  Let $z_i = e^{x_i} / \sum_j e^{x_j}$ (softmax). Then $\nabla f(x) = z$ and $\nabla^2 f(x) = \operatorname{diag}(z) - z z^\top$. For any $v \in \mathbb{R}^n$, $v^\top \nabla^2 f(x) v = \sum z_i v_i^2 - (\sum z_i v_i)^2 \ge 0$ by Cauchy-Schwarz ($\operatorname{Var}_z(v) \ge 0$)!
