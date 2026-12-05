# Module 03: Quiz & Detailed Solutions

> **Topic:** Normalizing Flows, Affine Coupling (RealNVP) & IWAE  
> **Instructions:** Solve all 4 questions before expanding the solutions.

---

### Question 1
In a **RealNVP Affine Coupling Layer**, why do the scale $s(\mathbf{x}_{1:d})$ and translation $t(\mathbf{x}_{1:d})$ neural networks **not** need to be invertible themselves?
- (A) Because $\mathbf{y}_{1:d} = \mathbf{x}_{1:d}$ passes through unchanged, so during inversion $s(\mathbf{y}_{1:d})$ and $t(\mathbf{y}_{1:d})$ are simply evaluated in the forward direction on $\mathbf{y}_{1:d}$.
- (B) Because $s$ and $t$ are always linear matrices.
- (C) Because Normalizing Flows do not require an inverse.
- (D) Because $\det J = 0$.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(A)**

**Step-by-Step Explanation:**
Since the first half $\mathbf{y}_{1:d} = \mathbf{x}_{1:d}$ is identical at input and output, inverting $\mathbf{y}_{d+1:D}$ only needs forward evaluations of $s(\mathbf{y}_{1:d})$ and $t(\mathbf{y}_{1:d})$, allowing $s$ and $t$ to be arbitrarily deep ResNets/Transformers!

</details>

---

### Question 2 (Numerical)
A 4D RealNVP coupling layer transforms $\mathbf{x} = [x_1, x_2, x_3, x_4]$ by keeping $x_1, x_2$ unchanged and computing $s(x_1, x_2) = [0.5, -1.5]$. What is $\log|\det J|$ for this layer?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`-1.0`**

**Step-by-Step Explanation:**
$\log|\det J| = \sum_j s(\mathbf{x}_{1:2})_j = 0.5 + (-1.5) = -1.0$.

</details>

---

### Question 3
In an **Importance Weighted Autoencoder (IWAE)** with $K$ latent samples, how does $\mathcal{L}_K(\mathbf{x})$ compare to the standard 1-sample VAE ELBO $\mathcal{L}_1(\mathbf{x})$?
- (A) $\mathcal{L}_K(\mathbf{x}) \le \mathcal{L}_1(\mathbf{x})$
- (B) $\mathcal{L}_1(\mathbf{x}) \le \mathcal{L}_K(\mathbf{x}) \le \log p_\theta(\mathbf{x})$, converging to $\log p_\theta(\mathbf{x})$ as $K \to \infty$
- (C) $\mathcal{L}_K(\mathbf{x}) = \mathcal{L}_1(\mathbf{x})$ for all $K$
- (D) $\mathcal{L}_K(\mathbf{x}) > \log p_\theta(\mathbf{x})$

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Averaging $K$ importance weights inside the logarithm before taking $\mathbb{E}[\log(\cdot)]$ strictly tightens the Jensen lower bound as $K$ increases, converging to $\log p_\theta(\mathbf{x})$ as $K \to \infty$.

</details>

---

### Question 4 (Numerical)
In a RealNVP inverse pass, $y_1 = 2.0, y_2 = 11.0$, $s(2.0) = 0.0$, and $t(2.0) = 3.0$. Recover $x_2$.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`8.0`**

**Step-by-Step Explanation:**
$x_2 = (y_2 - t(y_1)) \cdot \exp(-s(y_1)) = (11.0 - 3.0) \cdot e^0 = 8.0 \cdot 1 = 8.0$.

</details>
