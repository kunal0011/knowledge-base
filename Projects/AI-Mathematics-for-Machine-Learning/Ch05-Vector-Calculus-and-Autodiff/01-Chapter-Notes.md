# Chapter 5: Vector Calculus and Automatic Differentiation

> **Reference:** Deisenroth, Faisal, Ong — *Mathematics for Machine Learning*, Ch. 5  
> **Companion Lab:** [ch05_vector_calculus.py](ch05_vector_calculus.py) | **Quiz:** [02-Quiz-and-Solutions.md](02-Quiz-and-Solutions.md)

---

## 1. Gradients & Jacobians (Numerator Layout)

For $f : \mathbb{R}^n \to \mathbb{R}^m$, the **Jacobian** $J_f(x) \in \mathbb{R}^{m \times n}$ collects all first-order partial derivatives:

$$
(J_f)_{ij} = \frac{\partial f_i}{\partial x_j}
$$

- When $m = 1$ (scalar loss $L : \mathbb{R}^n \to \mathbb{R}$), the Jacobian is a row vector $1 \times n$, and the **gradient** is its transpose $\nabla_x L = \left(\frac{\partial L}{\partial x}\right)^\top \in \mathbb{R}^n$.
- **Multivariable Chain Rule:** For $h(x) = g(f(x))$ with $f : \mathbb{R}^n \to \mathbb{R}^k$ and $g : \mathbb{R}^k \to \mathbb{R}^m$:

$$
J_h(x) = J_g(f(x)) \, J_f(x) \in \mathbb{R}^{m \times n}
$$

---

## 2. Essential Matrix Calculus Identities

Using numerator layout (or matching tensor shapes directly via differentials $df$):

| Function $f$ | Derivative / Gradient |
| :--- | :--- |
| $f(x) = a^\top x$ | $\nabla_x f = a$ |
| $f(x) = x^\top A x$ | $\nabla_x f = (A + A^\top) x$ (equals $2Ax$ if $A = A^\top$) |
| $f(x) = \|Ax - b\|_2^2$ | $\nabla_x f = 2 A^\top (Ax - b)$ |
| $f(X) = a^\top X b$ | $\nabla_X f = a b^\top$ |
| $f(X) = \operatorname{tr}(A X)$ | $\nabla_X f = A^\top$ |
| $f(X) = \log \det(X)$ ($X \succ 0$) | $\nabla_X f = X^{-1}$ |
| $f(X) = X^{-1}$ | $d(X^{-1}) = -X^{-1} (dX) X^{-1}$ |

### Differential Trick for Fast Matrix Derivatives
Take the first-order differential $df$, rewrite it as $df = \operatorname{tr}(G^\top dX)$, and immediately read off $\nabla_X f = G$.

**Example:** Let $f(X) = \operatorname{tr}(X^\top A X)$:

$$
df = \operatorname{tr}((dX)^\top A X + X^\top A \, dX) = \operatorname{tr}((A X)^\top dX + (A^\top X)^\top dX) = \operatorname{tr}(((A + A^\top)X)^\top dX)
$$

Hence $\nabla_X f = (A + A^\top)X$.

---

## 3. Backpropagation & Reverse-Mode Automatic Differentiation

Consider a scalar loss $L = f_K \circ f_{K-1} \circ \dots \circ f_1(x)$ where $z_0 = x$ and $z_k = f_k(z_{k-1}) \in \mathbb{R}^{d_k}$.

- **Forward-mode AD (JVP — Jacobian-Vector Product):** Propagates tangents $\dot{z}_k = J_{f_k}(z_{k-1}) \dot{z}_{k-1}$ from $k=1 \to K$. Efficient when input dim $n \ll$ output dim $m$ (e.g., Physics-Informed NNs, Hessian-vector products).
- **Reverse-mode AD / Backprop (VJP — Vector-Jacobian Product):** Propagates adjoints $\bar{z}_{k-1}^\top = \bar{z}_k^\top J_{f_k}(z_{k-1})$ from $k=K \to 1$, starting with $\bar{z}_K = 1$. Efficient when $m = 1 \ll n$ (all neural network training!).

### Worked Numerical 1: Reverse-Mode AD on a Scalar Computational Graph
Compute $L = (x_1 x_2 + \sin(x_1))^2$ and $\nabla_x L$ at $(x_1, x_2) = (0, 3)$.

**Forward pass:**
- $a = x_1 x_2 = 0 \cdot 3 = 0$
- $b = \sin(x_1) = \sin(0) = 0$
- $c = a + b = 0$
- $L = c^2 = 0$

Wait — at $x_1 = 0$, $c=0$ makes all partials $0$! Let's evaluate at $(x_1, x_2) = (\pi/2, 2)$ instead so gradients are non-trivial:
- $a = (\pi/2)\cdot 2 = \pi$
- $b = \sin(\pi/2) = 1$
- $c = \pi + 1$
- $L = (\pi + 1)^2$

**Reverse pass (adjoints $\bar{u} = \frac{\partial L}{\partial u}$):**
- $\bar{L} = 1$
- $\bar{c} = 2c = 2(\pi + 1)$
- $\bar{a} = \bar{c} \cdot 1 = 2(\pi + 1)$, $\quad \bar{b} = \bar{c} \cdot 1 = 2(\pi + 1)$
- $\bar{x}_2 = \bar{a} \cdot x_1 = 2(\pi + 1) \cdot \frac{\pi}{2} = \pi(\pi + 1)$
- $\bar{x}_1 = \bar{a} \cdot x_2 + \bar{b} \cdot \cos(x_1) = 2(\pi + 1)\cdot 2 + 2(\pi + 1)\cdot 0 = 4(\pi + 1)$

Notice how `x_1` accumulates gradients from **both** fan-out paths ($a$ and $b$)!

---

## 4. Hessians, Taylor Series & Linearization

### Hessian Matrix
For $f : \mathbb{R}^n \to \mathbb{R}$ ($C^2$-smooth), the **Hessian** $H_f(x) \in \mathbb{R}^{n \times n}$ is symmetric:

$$
(H_f)_{ij} = \frac{\partial^2 f}{\partial x_i \partial x_j} = (H_f)_{ji}
$$

### Second-Order Multivariate Taylor Expansion
Around $x_0$:

$$
f(x_0 + \delta) = f(x_0) + \nabla f(x_0)^\top \delta + \frac{1}{2} \delta^\top H_f(x_0) \delta + O(\|\delta\|_2^3)
$$

- **Local curvature test at $\nabla f(x_0) = 0$:**
  - $H_f(x_0) \succ 0 \implies$ strict local minimum
  - $H_f(x_0) \prec 0 \implies$ strict local maximum
  - Indefinite $H_f(x_0) \implies$ saddle point

### Worked Numerical 2: Softmax / Log-Sum-Exp Gradient & Hessian
Let $f(z) = \log \sum_{i=1}^K e^{z_i}$ (log-sum-exp) and $p_i = \frac{e^{z_i}}{\sum_j e^{z_j}}$ (softmax).
1. **Gradient:** $\frac{\partial f}{\partial z_k} = \frac{e^{z_k}}{\sum_j e^{z_j}} = p_k \implies \nabla_z f = p$.
2. **Hessian:** $\frac{\partial p_k}{\partial z_l} = p_k \delta_{kl} - p_k p_l \implies H_f(z) = \operatorname{diag}(p) - p p^\top$.
3. **PSD check (convexity of log-sum-exp):** For any $v \in \mathbb{R}^K$:

$$
v^\top H_f(z) v = \sum_k p_k v_k^2 - \left(\sum_k p_k v_k\right)^2 = \operatorname{Var}_{k \sim p}[v_k] \ge 0
$$

Thus log-sum-exp is **always convex**!

---

## 5. Connections to Production ML & Deep Learning

| Concept | Production ML / DL Application |
| :--- | :--- |
| **VJP vs. JVP** | **PyTorch (`torch.autograd`) & JAX (`jax.vjp`, `jax.jvp`):** Reverse-mode VJP trains billion-parameter LLMs in $O(1)$ backward passes per scalar loss; forward-mode JVP computes directional derivatives and exact Hessian-vector products ($Hv$) in $O(\text{params})$ memory. |
| **Linear Layer Backward Pass** | For $Y = X W^\top$, $dL = \operatorname{tr}(\bar{Y}^\top (dX W^\top + X dW^\top))$ gives $\bar{X} = \bar{Y} W$ and $\bar{W} = \bar{Y}^\top X$ directly! |
| **Log-Det Gradient** | **Normalizing Flows & Determinant Jacobians:** $\nabla_W \log|\det W| = W^{-\top}$ enables exact likelihood training of invertible architectures. |
| **Gauss-Newton / Fisher** | Approximating $H \approx J^\top H_{\text{loss}} J$ avoids computing expensive/indefinite second-order parameter derivatives in K-FAC and Natural Gradient. |
