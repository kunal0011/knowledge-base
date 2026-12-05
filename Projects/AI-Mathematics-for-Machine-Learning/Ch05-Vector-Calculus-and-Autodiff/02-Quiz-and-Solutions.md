# Chapter 5: Quiz and Full Solutions

---

## Questions

1. **Quadratic Gradient & Hessian:** Let $f(x) = \frac{1}{2} x^\top A x - b^\top x + c$, where $A \in \mathbb{R}^{n \times n}$ is symmetric. Compute $\nabla_x f(x)$ and $H_f(x)$.
2. **Linear Layer VJP:** Given $Y = X W + \mathbf{1} b^\top$ where $X \in \mathbb{R}^{N \times D}$, $W \in \mathbb{R}^{D \times M}$, $b \in \mathbb{R}^M$, and upstream gradient $\bar{Y} = \frac{\partial L}{\partial Y} \in \mathbb{R}^{N \times M}$, derive $\bar{X}, \bar{W}, \bar{b}$.
3. **Jacobian of Normalization:** For $y = \frac{x}{\|x\|_2}$ ($x \in \mathbb{R}^n \setminus \{0\}$), compute the Jacobian $J_y(x) \in \mathbb{R}^{n \times n}$ and verify that $J_y(x) x = 0$.
4. **Log-Determinant Gradient:** Using the differential identity $d(\log\det X) = \operatorname{tr}(X^{-1} dX)$ for $X \succ 0$, derive $\nabla_X \log\det(X^\top A X)$ for full-rank $X \in \mathbb{R}^{n \times n}$ and invertible $A \in \mathbb{R}^{n \times n}$.
5. **Hessian-Vector Product (Pearlmutter Trick):** Explain how to compute $H_f(x) v$ for $f : \mathbb{R}^n \to \mathbb{R}$ in $O(1)$ backward passes without materializing the $n \times n$ Hessian.
6. **Second-Order Taylor Approximation:** Approximate $f(x, y) = e^{x} \cos(y)$ to second order around $(0, 0)$.

---

## Full Solutions

### 1. Quadratic Gradient & Hessian
Using $d(\frac{1}{2} x^\top A x) = x^\top A \, dx$ (since $A = A^\top$):
- $\nabla_x f(x) = A x - b$
- $H_f(x) = A$

### 2. Linear Layer VJP
Write the differential of the scalar loss $L$:

$$
dL = \operatorname{tr}(\bar{Y}^\top dY) = \operatorname{tr}(\bar{Y}^\top (dX \, W + X \, dW + \mathbf{1} \, db^\top))
$$

By cyclic invariance of trace:
- $\operatorname{tr}(\bar{Y}^\top dX \, W) = \operatorname{tr}((W \bar{Y}^\top) dX) = \operatorname{tr}((\bar{Y} W^\top)^\top dX) \implies \bar{X} = \bar{Y} W^\top$
- $\operatorname{tr}(\bar{Y}^\top X \, dW) = \operatorname{tr}((X^\top \bar{Y})^\top dW) \implies \bar{W} = X^\top \bar{Y}$
- $\operatorname{tr}(\bar{Y}^\top \mathbf{1} db^\top) = (\bar{Y}^\top \mathbf{1})^\top db \implies \bar{b} = \bar{Y}^\top \mathbf{1} = \sum_{i=1}^N \bar{Y}_{i,:}^\top$

### 3. Jacobian of Normalization
Write $y_i = x_i (x^\top x)^{-1/2}$. Differentiating:

$$
\frac{\partial y_i}{\partial x_j} = \frac{\delta_{ij}}{\|x\|_2} - \frac{x_i x_j}{\|x\|_2^3} \implies J_y(x) = \frac{1}{\|x\|_2} \left( I - \frac{x x^\top}{\|x\|_2^2} \right)
$$

Notice $J_y(x) x = \frac{1}{\|x\|_2}(x - x) = 0$: scaling $x$ radially does not change the unit vector $x / \|x\|_2$!

### 4. Log-Determinant Gradient
Since $X, A$ are square and invertible, $\log\det(X^\top A X) = \log\det(X^\top) + \log\det(A) + \log\det(X) = 2\log|\det X| + \log|\det A|$.
Taking the differential:

$$
d f = 2 \operatorname{tr}(X^{-1} dX) = \operatorname{tr}((2 X^{-\top})^\top dX) \implies \nabla_X f = 2 X^{-\top}
$$

### 5. Hessian-Vector Product (Pearlmutter Trick)
Because $H_f(x) v = \nabla_x (\nabla_x f(x)^\top v) = J_{\nabla f}(x) v$, we can either:
1. Run reverse-mode AD to get $g(x) = \nabla_x f(x)$, then run **forward-mode AD (JVP)** on $g$ along tangent $v$ (**forward-over-reverse**, optimal and used in JAX `jax.jvp(jax.grad(f), (x,), (v,))`).
2. Or run reverse-mode AD on the scalar $\phi(x) = \nabla_x f(x)^\top v$ (**reverse-over-reverse**).

### 6. Second-Order Taylor Approximation
At $(0, 0)$:
- $f(0, 0) = 1$
- $\nabla f = [e^x \cos y, -e^x \sin y]^\top \implies \nabla f(0, 0) = [1, 0]^\top$
- $H_f(0, 0) = \begin{bmatrix} 1 & 0 \\ 0 & -1 \end{bmatrix}$

Thus:

$$
f(x, y) \approx 1 + x + \frac{1}{2}(x^2 - y^2)
$$
