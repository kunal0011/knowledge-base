# Chapters 16–18: Quiz & Detailed Solutions

> **Topic:** Representer Theorem, Mercer Kernels, Gaussian Processes & Marginal Likelihood  
> **Instructions:** Solve all 4 questions before expanding the solutions.

---

### Question 1
In **Gaussian Process (GP) Regression** with log marginal likelihood $\log p(\mathbf{y} \mid X) = -\frac{1}{2}\mathbf{y}^T K_y^{-1}\mathbf{y} - \frac{1}{2}\log|K_y| - \frac{N}{2}\log(2\pi)$, what role does the $-\frac{1}{2}\log|K_y|$ term play?
- (A) It measures training MSE.
- (B) It acts as an **automatic complexity penalty (Occam's Razor)**, penalizing overly flexible kernels (e.g., tiny lengthscale $\ell \to 0$) even when they fit training data perfectly.
- (C) It forces the predictive mean to zero.
- (D) It equals the number of support vectors.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
$-\frac{1}{2}\mathbf{y}^T K_y^{-1}\mathbf{y}$ rewards fitting the data, whereas $-\frac{1}{2}\log|K_y|$ penalizes large covariance volume (high model complexity). Together they automatically balance fit and complexity without needing a validation set.

</details>

---

### Question 2 (Numerical)
A GP with zero mean, kernel $k(x, x') = 2 \exp(-|x - x'|)$, and noise variance $\sigma_y^2 = 0.5$ observes $(x_1 = 1, y_1 = 5)$. Compute the posterior predictive mean $\mu_*$ and variance $\sigma_*^2$ at $x_* = 1$.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **$\mu_* = 4.0$, $\sigma_*^2 = 0.4$**

**Step-by-Step Explanation:**
$k(1, 1) = 2 e^0 = 2$, so $K_y = 2 + 0.5 = 2.5$.
- $\mu_* = k(1, 1) K_y^{-1} y_1 = 2 \cdot \frac{1}{2.5} \cdot 5 = \frac{10}{2.5} = 4.0$.
- $\sigma_*^2 = k(1, 1) - k(1, 1)^2 K_y^{-1} = 2 - \frac{4}{2.5} = 2 - 1.6 = 0.4$.

</details>

---

### Question 3
In the **Representer Theorem**, why must the orthogonal component $f_\perp \perp \text{span}\{k(\mathbf{x}_1, \cdot), \dots, k(\mathbf{x}_N, \cdot)\}$ vanish at the optimal regularized solution?
- (A) Because $f_\perp(\mathbf{x}_i) = \langle f_\perp, k(\mathbf{x}_i, \cdot)\rangle_{\mathcal{H}} = 0$ for all training points (zero effect on empirical loss) while strictly increasing $\|f\|_{\mathcal{H}}^2 = \|f_\parallel\|_{\mathcal{H}}^2 + \|f_\perp\|_{\mathcal{H}}^2$.
- (B) Because $k(\mathbf{x}_i, \mathbf{x}_i) = 0$.
- (C) Because $\lambda = 0$.
- (D) Because RKHS spaces are finite-dimensional.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(A)**

**Step-by-Step Explanation:**
By the reproducing property, $f(\mathbf{x}_i) = \langle f, k(\mathbf{x}_i, \cdot)\rangle_{\mathcal{H}}$. Thus $f_\perp$ is invisible at all $N$ training points, so setting $f_\perp = 0$ leaves the data loss identical while strictly decreasing the regularizer $\lambda\|f\|_{\mathcal{H}}^2$.

</details>

---

### Question 4
What is the time complexity of **exact** Gaussian Process inference (inverting $K_y \in \mathbb{R}^{N \times N}$ via Cholesky) for $N$ training points?
- (A) $O(N)$
- (B) $O(N \log N)$
- (C) $O(N^3)$
- (D) $O(2^N)$

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(C)**

**Step-by-Step Explanation:**
Cholesky decomposition of the dense $N \times N$ covariance matrix $K_y$ takes $O(N^3)$ time and $O(N^2)$ memory, which is why sparse/inducing-point GPs (Vol. 2) are used for large $N$.

</details>
