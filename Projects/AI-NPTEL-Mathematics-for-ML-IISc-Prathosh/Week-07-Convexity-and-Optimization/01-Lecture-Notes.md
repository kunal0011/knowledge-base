# Week 07: Convex Sets, Convex Functions, Smoothness, Strong Convexity, and GD Convergence

> **Course:** Mathematics for Machine Learning (IISc Bengaluru — Prof. A. P. Prathosh NPTEL Style)  
> **Prerequisites:** [Week 06: Matrix Calculus](../Week-06-Matrix-Calculus-and-MidSem/01-Lecture-Notes.md)  
> **Companion Lab:** [week07_convexity_pytorch.py](week07_convexity_pytorch.py)

---

## 1. Intuition & Motivation (101 Story)

Why can we guarantee that Logistic Regression, Ridge Regression, and SVMs **always** find the *exact global optimum* regardless of where Gradient Descent starts, whereas Deep Neural Networks get stuck in saddle points or different local minima?

The dividing line is **Convexity**!
Think of a **convex function** as a single smooth salad bowl:
- Wherever you drop a marble inside the bowl, it rolls down to the **exact same bottom**—**every local minimum is automatically a global minimum!**
- Even better, if the bowl isn't too flat (**$\mu$-strongly convex**) and isn't infinitely steep/kinked (**$L$-smooth**), we can prove *exact mathematical rates* showing how fast Gradient Descent reaches $\epsilon$-optimality: $O(1/T)$ for smooth convex functions, and **exponentially fast** $O(\kappa \log(1/\epsilon))$ for smooth strongly convex functions!

---

## 2. Key Idea & Geometric Interpretation

### 2.1 Convex Sets & Convex Functions
- **Convex Set $C \subseteq \mathbb{R}^n$:** For any $\mathbf{x}, \mathbf{y} \in C$ and $\theta \in [0, 1]$, the entire line segment $\theta\mathbf{x} + (1 - \theta)\mathbf{y}$ stays inside $C$ (e.g., $\ell_p$ balls for $p \ge 1$, hyperplanes, half-spaces, PSD cone $\mathbb{S}_+^n$).
- **Convex Function $f : C \to \mathbb{R}$:** The chord connecting any two points on the graph lies *on or above* the graph:

$$
f\big(\theta\mathbf{x} + (1 - \theta)\mathbf{y}\big) \le \theta f(\mathbf{x}) + (1 - \theta)f(\mathbf{y}), \qquad \forall \theta \in [0, 1]
$$

  Equivalently, its **epigraph** $\{(\mathbf{x}, t) : f(\mathbf{x}) \le t\}$ is a convex set!

### 2.2 First-Order & Second-Order Characterizations
- **First-Order (Tangent Underestimator):** Differentiable $f$ is convex iff its linear Taylor approximation at *any* $\mathbf{x}$ lies **below** $f$ everywhere:

$$
f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^T (\mathbf{y} - \mathbf{x})
$$

  *Immediate corollary:* If $\nabla f(\mathbf{x}^*) = \mathbf{0}$, then $f(\mathbf{y}) \ge f(\mathbf{x}^*)$ for *all* $\mathbf{y}$—so **any stationary point is a global minimum!**
- **Second-Order:** $C^2$ function $f$ is convex iff $\nabla^2 f(\mathbf{x}) \succeq 0$ everywhere!

---

## 3. Mathematical Formulation & Complete Derivations

### 3.1 $L$-Smoothness and $\mu$-Strong Convexity
Let $f$ be $C^2$. Its Hessian eigenvalues $\lambda_i(\nabla^2 f(\mathbf{x}))$ are sandwiched by two constants $\mu \le L$:
1. **$L$-Smoothness ($L$-Lipschitz Gradient):** $\|\nabla f(\mathbf{y}) - \nabla f(\mathbf{x})\|_2 \le L \|\mathbf{y} - \mathbf{x}\|_2$ (equivalently $\nabla^2 f(\mathbf{x}) \preceq L I$).
   Integrating twice gives the **Quadratic Upper Bound (Descent Lemma)**:

$$
f(\mathbf{y}) \le f(\mathbf{x}) + \nabla f(\mathbf{x})^T(\mathbf{y} - \mathbf{x}) + \frac{L}{2}\|\mathbf{y} - \mathbf{x}\|_2^2
$$

2. **$\mu$-Strong Convexity ($\mu > 0$):** $\nabla^2 f(\mathbf{x}) \succeq \mu I$, giving the **Quadratic Lower Bound**:

$$
f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^T(\mathbf{y} - \mathbf{x}) + \frac{\mu}{2}\|\mathbf{y} - \mathbf{x}\|_2^2
$$

### 3.2 Proof of Linear Convergence of Gradient Descent ($\mu$-Strongly Convex & $L$-Smooth)
Let $\mathbf{x}^*$ be the unique global minimum ($\nabla f(\mathbf{x}^*) = \mathbf{0}$), and run GD with step size $\eta = \frac{1}{L}$:

$$
\mathbf{x}_{t+1} = \mathbf{x}_t - \frac{1}{L}\nabla f(\mathbf{x}_t)
$$

1. Plug $\mathbf{y} = \mathbf{x}_{t+1}$ into the Descent Lemma:

$$
f(\mathbf{x}_{t+1}) \le f(\mathbf{x}_t) + \nabla f(\mathbf{x}_t)^T\left(-\frac{1}{L}\nabla f(\mathbf{x}_t)\right) + \frac{L}{2}\left\|\frac{1}{L}\nabla f(\mathbf{x}_t)\right\|_2^2 = f(\mathbf{x}_t) - \frac{1}{2L}\|\nabla f(\mathbf{x}_t)\|_2^2
$$

2. By $\mu$-strong convexity, minimizing the RHS of $f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^T(\mathbf{y}-\mathbf{x}) + \frac{\mu}{2}\|\mathbf{y}-\mathbf{x}\|_2^2$ over $\mathbf{y}$ gives the **Polyak-Łojasiewicz (PL) Inequality**:

$$
f(\mathbf{x}_t) - f(\mathbf{x}^*) \le \frac{1}{2\mu}\|\nabla f(\mathbf{x}_t)\|_2^2 \implies \|\nabla f(\mathbf{x}_t)\|_2^2 \ge 2\mu \big(f(\mathbf{x}_t) - f(\mathbf{x}^*)\big)
$$

3. Substitute this into step 1 and subtract $f(\mathbf{x}^*)$ from both sides:

$$
f(\mathbf{x}_{t+1}) - f(\mathbf{x}^*) \le f(\mathbf{x}_t) - f(\mathbf{x}^*) - \frac{\mu}{L}\big(f(\mathbf{x}_t) - f(\mathbf{x}^*)\big) = \left(1 - \frac{\mu}{L}\right)\big(f(\mathbf{x}_t) - f(\mathbf{x}^*)\big)
$$

By induction, with **condition number** $\kappa = L / \mu \ge 1$:

$$
f(\mathbf{x}_T) - f(\mathbf{x}^*) \le \left(1 - \frac{1}{\kappa}\right)^T \big(f(\mathbf{x}_0) - f(\mathbf{x}^*)\big) \le e^{-T/\kappa}\big(f(\mathbf{x}_0) - f(\mathbf{x}^*)\big)
$$

Thus GD achieves $\epsilon$-suboptimality in $T = O(\kappa \log(1/\epsilon))$ iterations (**linear convergence** in log-error!). *(For smooth convex functions with $\mu = 0$, GD achieves $O(1/T)$ sublinear convergence.)*

### 3.3 Jensen's Inequality (Discrete & Integral Forms)
If $f$ is convex and $X$ is a random variable:

$$
f(\mathbb{E}[X]) \le \mathbb{E}[f(X)]
$$

(For **concave** functions like $\log(\cdot)$, the inequality flips: $\log(\mathbb{E}[X]) \ge \mathbb{E}[\log X]$, which immediately proves Gibbs' inequality $D_{\text{KL}} \ge 0$ and the ELBO!)

---

## 4. Research Context & Landmark References

| Reference | Authors / Year | Relevance to ML |
| :--- | :--- | :--- |
| **Convex Optimization** | Boyd & Vandenberghe (2004) | The definitive textbook on convex sets, duality, and interior-point methods. |
| **Introductory Lectures on Convex Optimization** | Nesterov (2004) | Proved accelerated $O(1/T^2)$ and $O(\sqrt{\kappa}\log(1/\epsilon))$ lower/upper bounds. |

---

## 5. Worked Numericals

### Numerical 1: Finding $\mu$ and $L$ for Ridge Regression
Consider $f(\mathbf{w}) = \frac{1}{2}\|A\mathbf{w} - \mathbf{b}\|_2^2 + \frac{\lambda}{2}\|\mathbf{w}\|_2^2$ where $A^T A$ has eigenvalues $\sigma_{\min}^2 = 2$ and $\sigma_{\max}^2 = 18$, and $\lambda = 2$. Find $\mu$, $L$, $\kappa$, and the optimal GD step size $\eta = 1/L$.

**Solution:**
1. Hessian: $\nabla^2 f(\mathbf{w}) = A^T A + \lambda I$, whose eigenvalues are $\sigma_i^2 + \lambda$.
2. $\mu = \sigma_{\min}^2 + \lambda = 2 + 2 = 4$.
3. $L = \sigma_{\max}^2 + \lambda = 18 + 2 = 20$.
4. Condition number $\kappa = \frac{L}{\mu} = \frac{20}{4} = 5$, and $\eta = \frac{1}{L} = \frac{1}{20} = 0.05$.

### Numerical 2: Checking Convexity via Hessian
Is $f(x_1, x_2) = x_1^2 + 4x_1 x_2 + 5x_2^2 - \ln(x_1)$ convex on $x_1 > 0$?

**Solution:**

$$
H_f = \begin{bmatrix} 2 + \frac{1}{x_1^2} & 4 \\ 4 & 10 \end{bmatrix}
$$

For $x_1 > 0$: $H_{11} = 2 + \frac{1}{x_1^2} > 2 > 0$, and $\det(H_f) = (2 + \frac{1}{x_1^2})(10) - 16 = 4 + \frac{10}{x_1^2} > 0$. By Sylvester's criterion, $H_f \succ 0$ everywhere on $x_1 > 0$, so $f$ is **strictly convex**!

---

### Numerical 3: Jensen's Inequality Verification for $f(x) = x^2$ and $\ln(x)$

Let $X$ take values $1$ and $3$ with equal probability $0.5$ ($\mathbb{E}[X] = 2$). Verify Jensen's inequality for convex $x^2$ and concave $\ln(x)$.

**Solution:**
- **Convex $x^2$:** $\mathbb{E}[X^2] = 0.5(1) + 0.5(9) = \mathbf{5.0} \ge (\mathbb{E}[X])^2 = 2^2 = \mathbf{4.0}$.
- **Concave $\ln x$:** $\mathbb{E}[\ln X] = 0.5(0) + 0.5\ln(3) \approx \mathbf{0.5493} \le \ln(\mathbb{E}[X]) = \ln(2) \approx \mathbf{0.6931}$.

### Numerical 4: Iteration Count for Linear Convergence

If $\kappa = L/\mu = 20$ and initial gap is $f(\mathbf{x}_0) - f(\mathbf{x}^*) = 100$, how many GD iterations ($\eta = 1/L$) guarantee $f(\mathbf{x}_T) - f(\mathbf{x}^*) \le 10^{-3}$ using $100 e^{-T/\kappa} \le 10^{-3}$?

**Solution:**
$e^{-T/20} \le 10^{-5} \implies T \ge 20 \ln(10^5) \approx 20(11.5129) \approx \mathbf{231\text{ steps}}$.

---

## 6. Common Pitfalls & Summary Checklist

- **Pitfall 1 — Confusing Linear Convergence with $O(1/T)$:** In optimization, "linear convergence" means the error shrinks by a constant factor $\rho < 1$ per step ($\epsilon_T \le \rho^T \epsilon_0$), which is *exponential* in $T$ (a straight line on a log-error plot!).
- **Pitfall 2 — Operations Preserving Convexity:** Nonnegative weighted sums, pointwise maximum $\max_i f_i(\mathbf{x})$, and composition with affine maps $f(A\mathbf{x} + \mathbf{b})$ all preserve convexity; *differences* or *products* of convex functions generally do NOT.

**Checklist:**
- [ ] Prove the linear convergence bound $(1 - \mu/L)^T$ for $L$-smooth, $\mu$-strongly convex GD.
- [ ] Compute $\mu, L, \kappa$ from the Hessian of Ridge/Logistic regression.
- [ ] Run [week07_convexity_pytorch.py](week07_convexity_pytorch.py) to observe $O(1/T)$ vs. linear convergence.
