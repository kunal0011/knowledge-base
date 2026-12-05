# Chapters 19–21: Quiz & Detailed Solutions

> **Topic:** Learning Theory (VC Dim), Probabilistic PCA, GMMs & EM Monotonicity  
> **Instructions:** Solve all 4 questions before expanding the solutions.

---

### Question 1
Why does **EM (Expectation-Maximization)** guarantee that the observed data log-likelihood $\log p(\mathcal{D} \mid \theta^{(t+1)}) \ge \log p(\mathcal{D} \mid \theta^{(t)})$ at every iteration?
- (A) Because the observed log-likelihood is concave in $\theta$.
- (B) Because the E-step sets $q(\mathbf{z}) = p(\mathbf{z} \mid \mathbf{x}, \theta^{(t)})$, making the ELBO touch $\log p(\mathbf{x} \mid \theta^{(t)})$ tightly, and the M-step increases the ELBO, which is always a lower bound on $\log p(\mathbf{x} \mid \theta^{(t+1)})$.
- (C) Because EM uses Newton's method on the exact Hessian.
- (D) Because $r_{ik} \in \{0, 1\}$.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Chain of inequalities: $\log p(\mathcal{D} \mid \theta^{(t+1)}) \ge \mathcal{L}(q^{(t)}, \theta^{(t+1)}) \ge \mathcal{L}(q^{(t)}, \theta^{(t)}) = \log p(\mathcal{D} \mid \theta^{(t)})$.

</details>

---

### Question 2
In what limit does **GMM-EM** (with shared isotropic covariance $\Sigma_k = \sigma^2 I$ and equal priors $\pi_k = 1/K$) reduce to **K-Means clustering**?
- (A) $\sigma^2 \to \infty$
- (B) $\sigma^2 \to 0^+$ (making responsibilities $r_{ik}$ collapse to hard $0/1$ nearest-centroid assignments)
- (C) $K \to \infty$
- (D) $N \to 1$

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
$r_{ik} \propto \exp\big(-\frac{\|\mathbf{x}_i - \boldsymbol{\mu}_k\|_2^2}{2\sigma^2}\big)$. As $\sigma^2 \to 0^+$, the softmax temperature goes to zero, assigning $r_{ik} = 1$ strictly to the single closest centroid $\arg\min_k \|\mathbf{x}_i - \boldsymbol{\mu}_k\|_2^2$!

</details>

---

### Question 3 (Numerical)
Suppose 3 data points $x = [0, 2, 4]$ have E-step responsibilities for cluster $k=1$ equal to $r = [0.8, 0.2, 0.0]$. What are the M-step updates for $\pi_1$ and $\mu_1$?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **$\pi_1 = 1/3 \approx 0.3333$, $\mu_1 = 0.4$**

**Step-by-Step Explanation:**
- Effective count: $N_1 = 0.8 + 0.2 + 0.0 = 1.0$.
- $\pi_1 = \frac{N_1}{N} = \frac{1.0}{3} \approx 0.3333$.
- $\mu_1 = \frac{1}{N_1}(0.8(0) + 0.2(2) + 0.0(4)) = \frac{0.4}{1.0} = 0.4$.

</details>

---

### Question 4 (Numerical)
What is the **VC dimension** of a linear hyperplane classifier $\text{sign}(\mathbf{w}^T \mathbf{x} + b)$ in $\mathbb{R}^{10}$?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`11`**

**Step-by-Step Explanation:**
A linear threshold classifier with bias in $\mathbb{R}^d$ has VC dimension $d + 1 = 10 + 1 = 11$ (it can shatter any $11$ points in general position, e.g., $0$ and the $10$ standard basis vectors, but no set of $12$ points by Radon's theorem).

</details>
