# Chapter 02 Quiz & Detailed Solutions

> **Topic:** Neural Tangent Kernel (NTK), Lazy Training & Implicit Bias of GD  
> **Instructions:** Solve all 4 questions before expanding the solutions.

---

### Question 1
In the **infinite-width NTK regime** ($m \to \infty$), why does non-convex neural network training behave like convex kernel regression?
- (A) Because the NTK matrix $\Theta_t = J_{\theta_t} J_{\theta_t}^T$ stays constant ($\Theta_t \approx \Theta_0$) as weights move negligibly from $\theta_0$.
- (B) Because ReLU becomes linear at infinite width.
- (C) Because the learning rate must be infinite.
- (D) Because $N \to \infty$ forces $\Theta_0 = I$.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(A)**

**Step-by-Step Explanation:**
With NTK scaling, individual parameter changes are $O(1/\sqrt{m}) \to 0$, so the Jacobian $J_{\theta_t}$ stays frozen at $J_{\theta_0}$ and $f_{\theta_t}(\mathbf{x}) - f_{\theta_0}(\mathbf{x})$ obeys the exact linear ODE $\frac{d\mathbf{f}}{dt} = -\Theta_0(\mathbf{f} - \mathbf{y})$.

</details>

---

### Question 2
When Gradient Descent is initialized at $\mathbf{w}_0 = \mathbf{0}$ and optimizes unregularized MSE $\frac{1}{2}\|X\mathbf{w} - \mathbf{y}\|_2^2$ on an **underdetermined** system ($d > N$), which of the infinitely many zero-loss solutions does GD converge to?
- (A) A random solution in $\mathcal{N}(X)$
- (B) The unique **minimum-$\ell_2$-norm** solution $\mathbf{w}^* = X^+ \mathbf{y}$ lying strictly in $\mathcal{C}(X^T)$
- (C) The sparsest $\|\mathbf{w}\|_1$ solution
- (D) The maximum-norm solution

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Every gradient $X^T(X\mathbf{w} - \mathbf{y})$ lies in $\mathcal{C}(X^T) \perp \mathcal{N}(X)$, so $\mathbf{w}_t$ never acquires any component in $\mathcal{N}(X)$ and converges to the minimum-$\ell_2$-norm interpolator $X^+\mathbf{y}$.

</details>

---

### Question 3 (Numerical)
For $N = 2$ data points with parameter Jacobian $J = \begin{bmatrix} 2 & 1 \\ 0 & 2 \end{bmatrix}$, compute the empirical NTK matrix $\Theta = J J^T$ and $\text{tr}(\Theta)$.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **$\Theta = \begin{bmatrix} 5 & 2 \\ 2 & 4 \end{bmatrix}$, $\text{tr}(\Theta) = 9$**

**Step-by-Step Explanation:**
$$\Theta = \begin{bmatrix} 2 & 1 \\ 0 & 2 \end{bmatrix}\begin{bmatrix} 2 & 0 \\ 1 & 2 \end{bmatrix} = \begin{bmatrix} 2^2 + 1^2 & 0 + 2 \\ 0 + 2 & 0 + 2^2 \end{bmatrix} = \begin{bmatrix} 5 & 2 \\ 2 & 4 \end{bmatrix}, \quad \text{tr}(\Theta) = 5 + 4 = 9$$

</details>

---

### Question 4
According to Soudry et al. (2018), when Gradient Descent minimizes unregularized **Logistic Loss** on linearly separable data, what happens to $\mathbf{w}_t$ as $t \to \infty$?
- (A) $\|\mathbf{w}_t\|_2$ converges to $1$, and $\mathbf{w}_t$ stops moving.
- (B) $\|\mathbf{w}_t\|_2 \to \infty$, while the normalized direction $\mathbf{w}_t / \|\mathbf{w}_t\|_2$ converges to the **Hard-Margin SVM** direction!
- (C) $\mathbf{w}_t \to \mathbf{0}$.
- (D) Training error oscillates forever.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Because logistic loss only hits $0$ as margins $\to +\infty$, $\|\mathbf{w}_t\|_2$ grows as $O(\ln t)$, while the exponential tail of the loss forces the direction $\mathbf{w}_t/\|\mathbf{w}_t\|_2$ to maximize the minimum margin (SVM!).

</details>
