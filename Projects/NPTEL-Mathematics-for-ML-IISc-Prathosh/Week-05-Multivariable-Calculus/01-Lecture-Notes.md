# Week 05: Multivariable Calculus — Gradients, Directional Derivatives, Jacobians, and Hessians

> **Course:** Mathematics for Machine Learning (IISc Bengaluru — Prof. A. P. Prathosh NPTEL Style)  
> **Prerequisites:** [Week 04: SVD & Pseudoinverse](../Week-04-SVD-and-Pseudoinverse/01-Lecture-Notes.md)  
> **Companion Lab:** [week05_calculus_pytorch.py](week05_calculus_pytorch.py)

---

## 1. Intuition & Motivation (101 Story)

Imagine standing on a hilly terrain at coordinates $\mathbf{x} = (x_1, x_2)$, where your elevation is $f(\mathbf{x})$. You want to walk downhill as fast as possible to reach the valley floor:
- Which direction should you step? The **negative gradient** $-\nabla f(\mathbf{x})$!
- If you step in *any* unit direction $\mathbf{u}$, how steep is the slope? That is the **directional derivative** $D_{\mathbf{u}} f(\mathbf{x}) = \nabla f(\mathbf{x})^T \mathbf{u}$.
- Is the ground beneath your feet shaped like a bowl (local minimum), a dome (local maximum), or a Pringles chip (saddle point)? That curvature is captured by the **Hessian matrix** $H = \nabla^2 f(\mathbf{x})$!

Multivariable calculus turns 1D derivatives into vectors (**Gradients**), matrices (**Jacobians** for vector-valued maps, **Hessians** for second derivatives), and local quadratic models (**Taylor Expansions**) that power every optimization algorithm in ML.

---

## 2. Key Idea & Geometric Interpretation

### 2.1 Gradient $\perp$ Level Sets & Direction of Steepest Ascent
Consider a level curve $f(\mathbf{x}) = c$. If you walk along a smooth curve $\mathbf{x}(t)$ lying inside that level set, then $f(\mathbf{x}(t)) = c$ is constant, so by the chain rule:

$$
\frac{d}{dt} f(\mathbf{x}(t)) = \nabla f(\mathbf{x}(t))^T \mathbf{x}'(t) = 0
$$

Therefore, **$\nabla f(\mathbf{x})$ is always perpendicular (orthogonal) to the level set** at $\mathbf{x}$!
Moreover, by Cauchy-Schwarz:

$$
D_{\mathbf{u}} f(\mathbf{x}) = \nabla f(\mathbf{x})^T \mathbf{u} = \|\nabla f(\mathbf{x})\|_2 \|\mathbf{u}\|_2 \cos\theta \le \|\nabla f(\mathbf{x})\|_2
$$

The directional derivative is **maximized** ($\theta = 0$) when $\mathbf{u} = \frac{\nabla f(\mathbf{x})}{\|\nabla f(\mathbf{x})\|_2}$ (**steepest ascent**) and **minimized** ($\theta = 180^\circ$) along $-\nabla f(\mathbf{x})$ (**steepest descent**).

### 2.2 Jacobian vs. Hessian
- **Jacobian $J_{\mathbf{f}}(\mathbf{x}) \in \mathbb{R}^{m \times n}$:** First derivatives of a vector-valued function $\mathbf{f} : \mathbb{R}^n \to \mathbb{R}^m$, where $J_{ij} = \frac{\partial f_i}{\partial x_j}$. Geometrically, $\mathbf{f}(\mathbf{x} + \Delta\mathbf{x}) \approx \mathbf{f}(\mathbf{x}) + J_{\mathbf{f}}(\mathbf{x})\Delta\mathbf{x}$ is the **best linear approximation** at $\mathbf{x}$, and $|\det J_{\mathbf{f}}(\mathbf{x})|$ measures local volume scaling (used in Normalizing Flows & SAC's $\tanh$ Jacobian!).
- **Hessian $H_f(\mathbf{x}) \in \mathbb{R}^{n \times n}$:** Matrix of second partial derivatives of a scalar function $f : \mathbb{R}^n \to \mathbb{R}$, where $H_{ij} = \frac{\partial^2 f}{\partial x_i \partial x_j}$. By Schwarz's Theorem, if $f$ is $C^2$-smooth, $H_f$ is **symmetric** ($H_{ij} = H_{ji}$).

---

## 3. Mathematical Formulation & Complete Derivations

### 3.1 Multivariable Taylor Expansion (First & Second Order)
For a $C^2$ scalar function $f : \mathbb{R}^n \to \mathbb{R}$ around $\mathbf{x}$ with small step $\mathbf{p} \in \mathbb{R}^n$:

$$
f(\mathbf{x} + \mathbf{p}) = f(\mathbf{x}) + \nabla f(\mathbf{x})^T \mathbf{p} + \frac{1}{2} \mathbf{p}^T H_f(\mathbf{x}) \mathbf{p} + o(\|\mathbf{p}\|_2^2)
$$

**Why Gradient Descent Decreases Loss:** Set $\mathbf{p} = -\eta \nabla f(\mathbf{x})$ for small $\eta > 0$:

$$
f(\mathbf{x} - \eta \nabla f(\mathbf{x})) \approx f(\mathbf{x}) - \eta \|\nabla f(\mathbf{x})\|_2^2 + O(\eta^2) < f(\mathbf{x}) \quad (\text{whenever } \nabla f(\mathbf{x}) \neq \mathbf{0})
$$

### 3.2 Second-Order Optimality Conditions via Eigenvalues of $H_f$
At a critical point $\mathbf{x}^*$ where $\nabla f(\mathbf{x}^*) = \mathbf{0}$, Taylor's theorem becomes:

$$
f(\mathbf{x}^* + \mathbf{p}) - f(\mathbf{x}^*) \approx \frac{1}{2} \mathbf{p}^T H_f(\mathbf{x}^*) \mathbf{p}
$$

Using Week 03's Spectral Theorem for symmetric $H_f(\mathbf{x}^*)$:
- **All $\lambda_i(H_f) > 0$ ($H_f \succ 0$):** $\mathbf{p}^T H_f \mathbf{p} > 0\;\forall \mathbf{p} \neq \mathbf{0} \implies$ **Strict Local Minimum**.
- **All $\lambda_i(H_f) < 0$ ($H_f \prec 0$):** $\mathbf{p}^T H_f \mathbf{p} < 0\;\forall \mathbf{p} \neq \mathbf{0} \implies$ **Strict Local Maximum**.
- **Mixed positive and negative $\lambda_i(H_f)$ (Indefinite):** Increases in some directions, decreases in others $\implies$ **Saddle Point**.

### 3.3 Newton's Method Derivation
Minimizing the second-order quadratic model $q(\mathbf{p}) = f(\mathbf{x}_t) + \nabla f(\mathbf{x}_t)^T \mathbf{p} + \frac{1}{2} \mathbf{p}^T H_f(\mathbf{x}_t) \mathbf{p}$ with respect to $\mathbf{p}$:

$$
\nabla_{\mathbf{p}} q(\mathbf{p}) = \nabla f(\mathbf{x}_t) + H_f(\mathbf{x}_t) \mathbf{p} = \mathbf{0} \implies \mathbf{p}^* = -H_f(\mathbf{x}_t)^{-1} \nabla f(\mathbf{x}_t)
$$

$$
\mathbf{x}_{t+1} = \mathbf{x}_t - H_f(\mathbf{x}_t)^{-1} \nabla f(\mathbf{x}_t)
$$

Near a strict local minimum, Newton's method achieves **quadratic convergence** ($\|\mathbf{x}_{t+1} - \mathbf{x}^*\| \le C \|\mathbf{x}_t - \mathbf{x}^*\|^2$), jumping to the exact minimum of any positive-definite quadratic in **1 step**!

---

## 4. Research Context & Landmark References

| Reference | Authors / Context | Relevance to ML |
| :--- | :--- | :--- |
| **Pearlmutter Trick (HvPs)** | Pearlmutter (1994) | Computes exact Hessian-vector products $H\mathbf{v}$ in $O(1)$ backprop passes without storing $H$. |
| **Identifying & Attacking Saddle Points** | Dauphin et al. (2014) | Used Hessian eigenvalue distributions to show saddle points dominate deep learning losses. |

---

## 5. Worked Numericals

### Numerical 1: Directional Derivative & Gradient Norm
Let $f(x, y) = x^2 y + 3 y^2$. Compute the directional derivative at $\mathbf{x}_0 = (1, 2)$ in the direction $\mathbf{v} = [3, 4]^T$.

**Solution:**
1. Gradient: $\nabla f(x, y) = \begin{bmatrix} 2xy \\ x^2 + 6y \end{bmatrix}$. At $(1, 2)$: $\nabla f(1, 2) = \begin{bmatrix} 2(1)(2) \\ 1^2 + 6(2) \end{bmatrix} = \begin{bmatrix} 4 \\ 13 \end{bmatrix}$.
2. **Normalize** $\mathbf{v}$ to a unit vector! $\|\mathbf{v}\|_2 = \sqrt{3^2 + 4^2} = 5$, so $\mathbf{u} = \frac{1}{5}[3, 4]^T = [0.6, 0.8]^T$.
3. Directional derivative:

$$
D_{\mathbf{u}} f(1, 2) = \nabla f(1, 2)^T \mathbf{u} = 4(0.6) + 13(0.8) = 2.4 + 10.4 = 12.8
$$

### Numerical 2: Classifying Critical Points via Hessian
Classify the critical point $(0, 0)$ of $f(x, y) = x^2 - 4xy + 5y^2$.

**Solution:**
1. $\nabla f = [2x - 4y,\; -4x + 10y]^T = [0, 0]^T$ at $(0, 0)$.
2. Hessian: $H = \begin{bmatrix} 2 & -4 \\ -4 & 10 \end{bmatrix}$.
3. $\text{tr}(H) = 12 > 0$ and $\det(H) = 20 - 16 = 4 > 0$, so both eigenvalues are positive ($H \succ 0$). Therefore $(0, 0)$ is a **strict local minimum**.

---

### Numerical 3: One Step of Newton's Method vs. Gradient Descent

Minimize $f(x, y) = x^2 + 4 y^2$ from $(x_0, y_0) = (2, 1)$ using 1 step of Newton's Method vs. GD ($\eta = 0.25$).

**Solution:**
$\nabla f(2, 1) = [4, 8]^T$, $H_f = \begin{bmatrix} 2 & 0 \\ 0 & 8 \end{bmatrix}$.
- **Newton:** $\mathbf{x}_1 = \begin{bmatrix} 2 \\ 1 \end{bmatrix} - \begin{bmatrix} 1/2 & 0 \\ 0 & 1/8 \end{bmatrix}\begin{bmatrix} 4 \\ 8 \end{bmatrix} = \begin{bmatrix} 0 \\ 0 \end{bmatrix}$ (exact global minimum in **1 step**!).
- **GD ($\eta=0.25$):** $\mathbf{x}_1 = [2, 1]^T - 0.25[4, 8]^T = [1, -1]^T$ ($y$ oscillates!).

### Numerical 4: Jacobian Determinant (Volume Scaling)

For polar-to-Cartesian $\mathbf{f}(r, \theta) = [r\cos\theta,\; r\sin\theta]^T$, compute $\det J_{\mathbf{f}}(r, \theta)$.

**Solution:**

$$
\det \begin{bmatrix} \cos\theta & -r\sin\theta \\ \sin\theta & r\cos\theta \end{bmatrix} = r\cos^2\theta + r\sin^2\theta = \mathbf{r}
$$

---

## 6. Common Pitfalls & Summary Checklist

- **Pitfall 1 — Forgetting to Normalize $\mathbf{v}$ in $D_{\mathbf{u}} f$:** The directional derivative requires a **unit** direction vector $\mathbf{u} = \mathbf{v}/\|\mathbf{v}\|_2$; dotting with an unnormalized $\mathbf{v}$ scales the answer by $\|\mathbf{v}\|_2$.
- **Pitfall 2 — Newton's Method Near Saddle Points:** If $H_f$ has negative eigenvalues, $-H_f^{-1}\nabla f$ actually moves **toward** the saddle point / local maximum! Damped/modified Newton or Trust-Region methods are needed for non-convex functions.

**Checklist:**
- [ ] Prove $\nabla f(\mathbf{x})$ is orthogonal to level sets and points in the direction of steepest ascent.
- [ ] Compute Jacobians, Hessians, directional derivatives, and classify critical points.
- [ ] Run [week05_calculus_pytorch.py](week05_calculus_pytorch.py) to verify automatic Jacobians, Hessians, and Newton's method.
