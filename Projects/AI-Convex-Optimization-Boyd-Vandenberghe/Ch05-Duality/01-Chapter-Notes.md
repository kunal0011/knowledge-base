# Chapter 5: Duality

> **Reference:** Boyd & Vandenberghe, *Convex Optimization*, Ch. 5  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch05_duality.py](ch05_duality.py)

---

## 5.1 The Lagrangian & Lagrange Dual Function

### Beginner's Intuition: Turning Hard Walls into Soft Fines!
Instead of forbidding $f_i(x) > 0$ with a hard wall, allow any $x$ — but charge a **fine** $\lambda_i \ge 0$ per unit of violation ($h_j(x) \neq 0$ gets price $\nu_j \in \mathbb{R}$):

$$
L(x, \lambda, \nu) = f_0(x) + \sum_{i=1}^m \lambda_i f_i(x) + \sum_{j=1}^p \nu_j h_j(x)
$$

Now minimize out $x$ freely to get the **Lagrange Dual Function**:

$$
g(\lambda, \nu) = \inf_{x \in \mathcal{D}} L(x, \lambda, \nu)
$$

*(Notice: $g(\lambda, \nu)$ is **always concave**, even if the original problem is non-convex!)*

---

## 5.2 Weak Duality, Strong Duality & Slater's Condition

- **Weak Duality ($d^* \le p^*$):** For **any** problem (convex or not!) and any $\lambda \succeq 0$, $g(\lambda, \nu) \le p^*$.
  - *Why?* For any feasible $x$, $f_i(x) \le 0$ and $\lambda_i \ge 0 \implies \lambda_i f_i(x) \le 0$, and $h_j(x) = 0 \implies L(x, \lambda, \nu) \le f_0(x)$. Taking $\inf$ over $x$ gives $g(\lambda, \nu) \le p^*$.
- **Strong Duality ($d^* = p^*$):** Zero duality gap! Holds for convex problems satisfying **Slater's Condition**: there exists a strictly feasible point $\tilde{x}$ ($f_i(\tilde{x}) < 0$ for all non-affine constraints, $A\tilde{x} = b$).

---

## 5.3 The KKT Conditions & Sensitivity Interpretation

Assuming differentiable functions and Strong Duality, $(x^*, \lambda^*, \nu^*)$ is primal-dual optimal **if and only if**:
1. **Primal feasibility:** $f_i(x^*) \le 0$, $h_j(x^*) = 0$
2. **Dual feasibility:** $\lambda_i^* \ge 0$
3. **Complementary slackness:** $\lambda_i^* f_i(x^*) = 0$ (for each $i$, either constraint is tight $f_i(x^*) = 0$ or its price $\lambda_i^* = 0$!)
4. **Stationarity:** $\nabla f_0(x^*) + \sum_{i=1}^m \lambda_i^* \nabla f_i(x^*) + \sum_{j=1}^p \nu_j^* \nabla h_j(x^*) = 0$

**Shadow Price (Sensitivity):** If you relax constraint $f_i(x) \le u_i$ slightly, the optimal value changes at rate $\frac{\partial p^*(0)}{\partial u_i} = -\lambda_i^*$!

---

## 5.4 Step-by-Step "Trivial" Details Explained

- **Why is $g(\lambda, \nu) = \inf_x L(x, \lambda, \nu)$ *always* concave?**
  For each fixed $x$, $L(x, \lambda, \nu)$ is an **affine** (linear + constant) function of $(\lambda, \nu)$. The pointwise infimum (minimum) of a family of affine functions is **always concave** (just like the pointwise maximum of affine functions is always convex!).
- **Why does Complementary Slackness $\lambda_i^* f_i(x^*) = 0$ hold under Strong Duality?**
  Look at the chain of inequalities at $(x^*, \lambda^*, \nu^*)$:

$$
p^* = d^* = g(\lambda^*, \nu^*) = \inf_x L(x, \lambda^*, \nu^*) \le L(x^*, \lambda^*, \nu^*) = f_0(x^*) + \sum_i \underbrace{\lambda_i^* f_i(x^*)}_{\le 0} \le f_0(x^*) = p^*
$$

  Because both ends equal $p^*$, every $\le$ must be an $=$! So $\sum_i \lambda_i^* f_i(x^*) = 0$, and since every term is $\le 0$, **every single term** $\lambda_i^* f_i(x^*) = 0$!
