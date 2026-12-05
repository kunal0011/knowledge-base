# Chapter 1: Introduction to Convex Optimization

> **Reference:** Boyd & Vandenberghe, *Convex Optimization*, Ch. 1  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch01_intro.py](ch01_intro.py)

---

## 1.1 Mathematical Optimization: The Standard Problem

### Beginner's Intuition: Making the Best Choice Under Rules
An optimization problem asks: *"Out of all choices $x \in \mathbb{R}^n$ that obey our rules (constraints), which one gives the lowest cost?"*

$$
\begin{aligned}
\min_{x \in \mathbb{R}^n} \quad & f_0(x) && \text{(objective / cost function)} \\
\text{subject to} \quad & f_i(x) \le b_i, \quad i = 1, \dots, m && \text{(inequality constraints)}
\end{aligned}
$$

- **Why is general nonlinear optimization hard?** Because non-convex functions can have millions of **local traps** (valleys that look like the bottom locally, but aren't the global bottom!).
- **Why is Convex Optimization the "Sweet Spot"?** A problem is **convex** if the objective $f_0$ and every constraint $f_i$ are **convex** functions:

$$
f_i(\alpha x + \beta y) \le \alpha f_i(x) + \beta f_i(y) \quad (\alpha, \beta \ge 0, \; \alpha + \beta = 1)
$$

For convex problems, **every local minimum is guaranteed to be a global minimum!** We can solve problems with thousands of variables reliably in polynomial time.

---

## 1.2 Three Classic Classes (From Easy to General)

1. **Least Squares:** $\min_x \|Ax - b\|_2^2$ (no constraints). Has an **exact** closed-form solution $x^* = (A^\top A)^{-1} A^\top b$ (Strang Ch. 4!).
2. **Linear Programming (LP):** $\min_x c^\top x$ subject to $a_i^\top x \le b_i$. Objective and constraints are all linear (flat!).
3. **Convex Optimization:** Encompasses LS, LP, QP, SOCP, SDP, Logistic Regression, SVMs, and Maximum Entropy.

---

## 1.3 Step-by-Step "Trivial" Details Explained

- **Why do we only write $\min$ (and not $\max$)?** Maximizing $f_0(x)$ is identical to minimizing $-f_0(x)$! (Just flip the sign of the optimal value at the end.)
- **Why does $\alpha, \beta \ge 0, \alpha + \beta = 1$ mean "line segment"?** Setting $\alpha = 1 - t, \beta = t$ ($0 \le t \le 1$) gives $(1-t)x + ty = x + t(y - x)$, which walks straight from $x$ ($t=0$) to $y$ ($t=1$). So $f(\text{point on segment}) \le \text{line between } f(x) \text{ and } f(y)$ means the graph curves **upward like a bowl**!
