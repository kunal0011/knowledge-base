# Chapter 02 Quiz & Detailed Solutions

> **Topic:** Neural Tangent Kernel (NTK), Spectral Bias & Implicit Bias of GD  
> **Instructions:** Solve all 6 questions before expanding the solutions.

---

### Question 1
In the **infinite-width NTK regime** ($m \to \infty$), why does non-convex neural network training behave like convex kernel regression?
- (A) Because the empirical NTK matrix $\Theta_t = J_{\theta_t} J_{\theta_t}^T$ stays constant ($\Theta_t \approx \Theta_0$) as individual weights move negligibly from $\theta_0$.
- (B) Because ReLU becomes linear at infinite width.
- (C) Because the learning rate must be infinite.
- (D) Because $N \to \infty$ forces $\Theta_0 = I$.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(A)**

**Step-by-Step Explanation:**
With NTK scaling, weight perturbations vanish as $O(1/\sqrt{m})$, freezing the Jacobian at $J_{\theta_0}$ so $\frac{d\mathbf{f}_t}{dt} = -\Theta_0(\mathbf{f}_t - \mathbf{y})$ is a linear ODE with constant kernel $\Theta_0$.

</details>

---

### Question 2
When Gradient Descent is initialized at $\mathbf{w}_0 = \mathbf{0}$ and optimizes unregularized MSE $\frac{1}{2}\|X\mathbf{w} - \mathbf{y}\|_2^2$ on an **underdetermined** system ($P > N$), which of the infinitely many zero-loss solutions does GD converge to?
- (A) A random solution in $\mathcal{N}(X)$
- (B) The unique **minimum-$\ell_2$-norm** solution $\mathbf{w}^* = X^+ \mathbf{y}$ lying strictly in $\mathcal{C}(X^T)$
- (C) The sparsest $\|\mathbf{w}\|_1$ solution
- (D) The maximum-norm solution

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Every gradient $X^T(X\mathbf{w} - \mathbf{y})$ lies in $\mathcal{C}(X^T) = \mathcal{N}(X)^\perp$. Starting at $\mathbf{w}_0 = \mathbf{0}$, $\mathbf{w}_t$ never enters $\mathcal{N}(X)$, converging to $X^+\mathbf{y}$.

</details>

---

### Question 3 (Numerical)
For $N = 2$ data points with parameter Jacobian $J = \begin{bmatrix} 2 & 1 \\ 0 & 2 \end{bmatrix}$, compute the empirical NTK matrix $\Theta = J J^T$ and $\text{tr}(\Theta)$.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **$\Theta = \begin{bmatrix} 5 & 2 \\ 2 & 4 \end{bmatrix}$, $\text{tr}(\Theta) = 9$**

**Step-by-Step Explanation:**
$$\Theta = \begin{bmatrix} 2 & 1 \\ 0 & 2 \end{bmatrix}\begin{bmatrix} 2 & 0 \\ 1 & 2 \end{bmatrix} = \begin{bmatrix} 5 & 2 \\ 2 & 4 \end{bmatrix}, \quad \text{tr}(\Theta) = 5 + 4 = 9$$

</details>

---

### Question 4
According to Soudry et al. (2018), when Gradient Descent minimizes unregularized **Logistic Loss** on linearly separable data, what happens to $\mathbf{w}_t$ as $t \to \infty$?
- (A) $\|\mathbf{w}_t\|_2$ converges to $1$, and $\mathbf{w}_t$ stops moving.
- (B) $\|\mathbf{w}_t\|_2 \to \infty$ (as $O(\ln t)$), while the normalized direction $\mathbf{w}_t / \|\mathbf{w}_t\|_2$ converges to the **Hard-Margin SVM** direction!
- (C) $\mathbf{w}_t \to \mathbf{0}$.
- (D) Training error oscillates forever.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Because logistic loss only reaches $0$ at infinite margin, $\|\mathbf{w}_t\|_2 \to \infty$, while the exponential tail $e^{-y_i \mathbf{w}^T\mathbf{x}_i}$ puts all weight on the minimum-margin support vectors, aligning $\mathbf{w}_t / \|\mathbf{w}_t\|_2$ with the max-margin SVM.

</details>

---

### Question 5
What is **Spectral Bias** in the NTK framework?
- (A) Neural networks learn high-frequency oscillations faster than smooth functions.
- (B) Because residual components along NTK eigenvector $\mathbf{u}_k$ decay as $e^{-\lambda_k t}$, neural networks learn smooth/low-frequency components (large $\lambda_k$) much faster than high-frequency noise (tiny $\lambda_k$).
- (C) Neural networks only use the smallest eigenvalue of the Hessian.
- (D) Spectral Bias refers to BatchNorm scaling.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
For typical NTK kernels (like RBF/ReLU), top eigenvectors correspond to smooth, low-frequency functions, which converge orders of magnitude faster than high-frequency components!

</details>

---

### Question 6 (Numerical)
Suppose $X = [3, 4] \in \mathbb{R}^{1 \times 2}$ and $y = 25$. Starting from $\mathbf{w}_0 = [0, 0]^T$, to what vector $\mathbf{w}_\infty$ does Gradient Descent on $\frac{1}{2}\|X\mathbf{w} - y\|_2^2$ converge?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`[3, 4]`**

**Step-by-Step Explanation:**
GD converges to $X^+ y = \frac{X^T}{\|X\|_2^2} y = \frac{[3, 4]^T}{3^2 + 4^2} \cdot 25 = \frac{[3, 4]^T}{25} \cdot 25 = [3, 4]^T$.

</details>
