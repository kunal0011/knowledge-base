# Chapter 9: Unconstrained Minimization

> **Reference:** Boyd & Vandenberghe, *Convex Optimization*, Ch. 9  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch09_unconstrained.py](ch09_unconstrained.py)

---

## 9.1 Strong Convexity & Condition Number

If $f$ is twice differentiable and **strongly convex**:

$$
m I \preceq \nabla^2 f(x) \preceq M I \quad (0 < m \le M)
$$

then $f$ is sandwiched between two bowls!
- **Bounding suboptimality without knowing $p^*$:** $f(x) - p^* \le \frac{1}{2m} \|\nabla f(x)\|_2^2$.
- **Condition Number $\kappa = M / m$:** Measures how elongated (canyon-like) the level sets are.

---

## 9.2 Gradient Descent & Backtracking Line Search

Update: $x^{(k+1)} = x^{(k)} - t_k \nabla f(x^{(k)})$.
- **Backtracking Line Search (Armijo Rule):** Start $t = 1$; while $f(x + t \Delta x) > f(x) + \alpha t \nabla f(x)^\top \Delta x$ (with $\alpha \in (0, 0.5)$), shrink $t \leftarrow \beta t$ ($\beta \in (0, 1)$).
- **Convergence Rate:** $f(x^{(k)}) - p^* \le c^k (f(x^{(0)}) - p^*)$ where $c \approx 1 - \frac{m}{M} = 1 - \frac{1}{\kappa}$.
  - *Problem:* If $\kappa = 10{,}000$, Gradient Descent zig-zags down the narrow canyon and takes $\sim 10{,}000$ steps!

---

## 9.3 Newton's Method (Fixing Ill-Conditioning!)

Instead of approximating $f$ as a flat slope (1st order), approximate $f$ as a **quadratic bowl** (2nd order) around $x$:

$$
\hat{f}(x + v) = f(x) + \nabla f(x)^\top v + \frac{1}{2} v^\top \nabla^2 f(x) v
$$

Setting $\nabla_v \hat{f}(x + v) = 0$ gives the **Newton Step**:

$$
\Delta x_{\text{nt}} = - \left(\nabla^2 f(x)\right)^{-1} \nabla f(x)
$$

- **Newton Decrement:** $\lambda(x) = \sqrt{\nabla f(x)^\top \nabla^2 f(x)^{-1} \nabla f(x)}$ (gives stopping rule $\lambda(x)^2 / 2 \le \epsilon$).
- **Two Phases:**
  1. *Damped phase:* $f$ decreases by at least a constant per step.
  2. *Quadratically convergent phase:* Once close, error squares each step ($10^{-2} \to 10^{-4} \to 10^{-8} \to 10^{-16}$ in **5–10 steps total**, completely independent of $\kappa$!)

---

## 9.4 Step-by-Step "Trivial" Details Explained

- **Why is Newton's Method invariant to rescaling coordinates ($x = T y$)?**
  If you stretch one axis by $100\times$, Gradient Descent zig-zags $10{,}000\times$ slower. Newton's Method multiplies by $(\nabla^2 f)^{-1}$, which automatically **un-stretches** the coordinates so a canyon looks like a round circle!
- **Why does $\Delta x_{\text{nt}}$ always point downhill when $\nabla^2 f(x) \succ 0$?**
  $\nabla f(x)^\top \Delta x_{\text{nt}} = -\nabla f(x)^\top (\nabla^2 f(x))^{-1} \nabla f(x) < 0$ (because the inverse of a PD matrix is also PD!).
