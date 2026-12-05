# Week 07: Weekly Quiz & Detailed Solutions

> **Topic:** Convex Sets, Convex Functions, $L$-Smoothness, Strong Convexity & GD Rates  
> **Instructions:** Solve all 6 questions before expanding the solutions.

---

### Question 1
Which of the following functions is **convex** on $\mathbb{R}^n$?
- (A) $f(\mathbf{x}) = \|\mathbf{x}\|_2^2 - \|\mathbf{x}\|_1$
- (B) $f(\mathbf{x}) = \log\left(\sum_{i=1}^n e^{x_i}\right)$ (Log-Sum-Exp)
- (C) $f(x) = \sin(x)$
- (D) $f(x) = -x^2$

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Log-Sum-Exp is a classic convex function (a smooth approximation to $\max_i x_i$); its Hessian is $\frac{1}{\mathbf{1}^T \mathbf{z}}(\text{diag}(\mathbf{z}) - \frac{\mathbf{z}\mathbf{z}^T}{\mathbf{1}^T\mathbf{z}}) \succeq 0$ where $z_i = e^{x_i}$. (A) is a difference of convex functions (not generally convex), (C) oscillates, and (D) is strictly concave.

</details>

---

### Question 2
For a differentiable convex function $f : \mathbb{R}^n \to \mathbb{R}$, which inequality holds for all $\mathbf{x}, \mathbf{y} \in \mathbb{R}^n$?
- (A) $f(\mathbf{y}) \le f(\mathbf{x}) + \nabla f(\mathbf{x})^T(\mathbf{y} - \mathbf{x})$
- (B) $f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^T(\mathbf{y} - \mathbf{x})$
- (C) $\nabla f(\mathbf{x})^T(\mathbf{y} - \mathbf{x}) \ge 0$
- (D) $f(\mathbf{y}) = f(\mathbf{x})$

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
The first-order convexity condition states that the linear tangent plane at $\mathbf{x}$ is a **global underestimator** of $f$, i.e., $f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^T(\mathbf{y} - \mathbf{x})$. Setting $\nabla f(\mathbf{x}) = \mathbf{0}$ immediately gives $f(\mathbf{y}) \ge f(\mathbf{x})$ for all $\mathbf{y}$ (global optimality!).

</details>

---

### Question 3 (Numerical)
A Ridge Regression objective is $f(\mathbf{w}) = \frac{1}{2}\|A\mathbf{w} - \mathbf{b}\|_2^2 + \frac{\lambda}{2}\|\mathbf{w}\|_2^2$, where the eigenvalues of $A^T A$ lie in $[1, 45]$ and $\lambda = 5$. What are the strong convexity constant $\mu$, smoothness constant $L$, and condition number $\kappa = L/\mu$?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **$\mu = 6$, $L = 50$, $\kappa = 25/3 \approx 8.33$**

**Step-by-Step Explanation:**
$\nabla^2 f(\mathbf{w}) = A^T A + \lambda I$. Adding $\lambda = 5$ shifts every eigenvalue by $+5$:
- $\mu = \lambda_{\min}(A^T A) + \lambda = 1 + 5 = 6$
- $L = \lambda_{\max}(A^T A) + \lambda = 45 + 5 = 50$
- $\kappa = \frac{L}{\mu} = \frac{50}{6} = \frac{25}{3} \approx 8.333$

</details>

---

### Question 4 (Numerical)
Suppose $f$ is $L$-smooth with $L = 10$ and $\mu$-strongly convex with $\mu = 2$. Starting with $f(\mathbf{x}_0) - f(\mathbf{x}^*) = 100$, what is the guaranteed upper bound on $f(\mathbf{x}_2) - f(\mathbf{x}^*)$ after **2 steps** of Gradient Descent with $\eta = 1/L = 0.1$?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`64`**

**Step-by-Step Explanation:**
Using $f(\mathbf{x}_T) - f(\mathbf{x}^*) \le \left(1 - \frac{\mu}{L}\right)^T \big(f(\mathbf{x}_0) - f(\mathbf{x}^*)\big)$:
- Contraction factor per step: $1 - \frac{2}{10} = 0.8$.
- After $T = 2$ steps: $(0.8)^2 \times 100 = 0.64 \times 100 = 64$.

</details>

---

### Question 5
What is the **Polyak-Łojasiewicz (PL) inequality** implied by $\mu$-strong convexity?
- (A) $\|\nabla f(\mathbf{x})\|_2^2 \ge 2\mu\big(f(\mathbf{x}) - f(\mathbf{x}^*)\big)$
- (B) $\|\nabla f(\mathbf{x})\|_2^2 \le 2\mu\big(f(\mathbf{x}) - f(\mathbf{x}^*)\big)$
- (C) $f(\mathbf{x}) \ge \mu \|\mathbf{x}\|_2^2$
- (D) $\nabla^2 f(\mathbf{x}) = \mu I$

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(A)**

**Step-by-Step Explanation:**
Minimizing the quadratic lower bound $f(\mathbf{x}) + \nabla f(\mathbf{x})^T(\mathbf{y}-\mathbf{x}) + \frac{\mu}{2}\|\mathbf{y}-\mathbf{x}\|_2^2$ over $\mathbf{y}$ yields $\mathbf{y}^* - \mathbf{x} = -\frac{1}{\mu}\nabla f(\mathbf{x})$ and minimum value $f(\mathbf{x}) - \frac{1}{2\mu}\|\nabla f(\mathbf{x})\|_2^2 \le f(\mathbf{x}^*)$, which rearranges to $\|\nabla f(\mathbf{x})\|_2^2 \ge 2\mu(f(\mathbf{x}) - f(\mathbf{x}^*))$. Even some non-convex functions satisfy PL locally and still enjoy linear GD convergence!

</details>

---

### Question 6
If $X$ is any random variable taking positive values, which inequality follows directly from **Jensen's Inequality** using the concavity of $\ln(\cdot)$?
- (A) $\mathbb{E}[\ln X] \ge \ln(\mathbb{E}[X])$
- (B) $\mathbb{E}[\ln X] \le \ln(\mathbb{E}[X])$
- (C) $\mathbb{E}[X^2] \le (\mathbb{E}[X])^2$
- (D) $\mathbb{E}[1/X] \le 1/\mathbb{E}[X]$

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Since $g(x) = -\ln(x)$ is convex (or $\ln(x)$ is concave), Jensen's inequality gives $\mathbb{E}[\ln X] \le \ln(\mathbb{E}[X])$. (By contrast, $x^2$ and $1/x$ on $x > 0$ are convex, so $\mathbb{E}[X^2] \ge (\mathbb{E}[X])^2$ and $\mathbb{E}[1/X] \ge 1/\mathbb{E}[X]$.)

</details>
