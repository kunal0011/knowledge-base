# Chapter 11: Interior-Point Methods

> **Reference:** Boyd & Vandenberghe, *Convex Optimization*, Ch. 11  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch11_interior_point.py](ch11_interior_point.py)

---

## 11.1 Turning Inequality Constraints into Smooth Walls (Log Barrier)

We want to solve:

$$
\min_x \; f_0(x) \quad \text{s.t.} \quad f_i(x) \le 0 \; (i=1,\dots,m), \quad Ax = b
$$

### Beginner's Intuition: Soft Electric Fence
Why can't we run Newton's method directly on $f_i(x) \le 0$? Because hard inequalities have sharp corners where derivatives don't exist!
**Interior-Point Idea:** Replace the hard indicator wall with a smooth **Logarithmic Barrier** $\phi(x) = -\sum_{i=1}^m \log(-f_i(x))$:
- Inside the feasible region ($f_i(x) < 0$), $\phi(x)$ is finite and smooth.
- As $x$ approaches the boundary ($f_i(x) \to 0^-$), $-\log(-f_i(x)) \to +\infty$ — pushing $x$ smoothly back inside!

Now solve a sequence of **equality-constrained** Newton problems (Ch. 10!) for increasing $t > 0$:

$$
x^*(t) = \arg\min_x \; t f_0(x) - \sum_{i=1}^m \log(-f_i(x)) \quad \text{s.t.} \quad Ax = b
$$

---

## 11.2 The Central Path & Exact Duality Gap ($m / t$)

As $t$ increases ($t = 1, 10, 100, 1000, \dots$), $x^*(t)$ traces the smooth **Central Path** straight toward $x^*$.
At $x^*(t)$, define dual variables $\lambda_i^*(t) = -\frac{1}{t f_i(x^*(t))} > 0$. Plugging into the Lagrangian proves a remarkable exact bound:

$$
f_0(x^*(t)) - p^* \le \frac{m}{t}
$$

**Why is $\frac{m}{t}$ so powerful?** You know **exactly** how close you are to $p^*$ at every outer iteration! To hit $10^{-6}$ accuracy, you just increase $t \leftarrow \mu t$ ($\mu \approx 10$–$20$) until $\frac{m}{t} < 10^{-6}$!

---

## 11.3 Step-by-Step "Trivial" Details Explained

- **Why does $f_0(x^*(t)) - p^* \le \frac{m}{t}$ hold?**
  At $x^*(t)$, the barrier optimality condition is $t \nabla f_0(x^*(t)) + \sum_{i=1}^m \frac{1}{-f_i(x^*(t))} \nabla f_i(x^*(t)) + A^\top \hat{\nu} = 0$.
  Divide by $t$ and set $\lambda_i = \frac{1}{-t f_i(x^*(t))} > 0$, $\nu = \hat{\nu}/t$: $x^*(t)$ minimizes the Lagrangian $L(x, \lambda, \nu)$! So the dual value is:

$$
g(\lambda, \nu) = f_0(x^*(t)) + \sum_{i=1}^m \underbrace{\lambda_i f_i(x^*(t))}_{= -1/t} = f_0(x^*(t)) - \frac{m}{t}
$$

  By Weak Duality ($g(\lambda, \nu) \le p^*$), $f_0(x^*(t)) - p^* \le \frac{m}{t}$!
