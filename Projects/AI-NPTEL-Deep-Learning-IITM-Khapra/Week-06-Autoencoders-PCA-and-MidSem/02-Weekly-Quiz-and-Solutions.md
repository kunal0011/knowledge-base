# Week 06: Weekly Quiz & Mid-Sem Review Solutions

> **Topic:** Autoencoders, PCA Equivalence, Denoising/Sparse/Contractive AEs, and Weeks 01–06 Review  
> **Instructions:** Solve all 6 questions before expanding the solutions.

---

### Question 1
A **linear** autoencoder with $k < d$ hidden units (no biases, centered data $X$) is trained to minimize $\|X - W_d W_e X\|_F^2$. Which statement is TRUE at the global optimum?
- (A) The columns of $W_d$ must be strictly orthogonal and unit-norm, identical to the top-$k$ PCA eigenvectors.
- (B) The columns of $W_d$ span the **exact same $k$-dimensional subspace** as the top-$k$ PCA eigenvectors, though they need not be orthogonal or axis-aligned.
- (C) The linear autoencoder finds the *bottom*-$k$ eigenvectors of $XX^T$.
- (D) The optimal weights are always unique.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
By the Eckart-Young-Mirsky theorem, the optimal rank-$k$ reconstruction is $U_k U_k^T X$. However, for *any* invertible $k \times k$ matrix $R$, $(U_k R)(R^{-1} U_k^T) X = U_k U_k^T X$ achieves the exact same minimum loss! Thus $W_d = U_k R$ spans the exact PCA subspace without necessarily being orthogonal.

</details>

---

### Question 2
In a **Denoising Autoencoder (DAE)** trained with Gaussian corruption $\tilde{\mathbf{x}} = \mathbf{x} + \boldsymbol{\epsilon}$, what geometric quantity does the residual $g(f(\tilde{\mathbf{x}})) - \tilde{\mathbf{x}}$ approximate?
- (A) The Hessian of the encoder weights
- (B) A vector pointing back toward the high-density data manifold (proportional to the score $\nabla_{\tilde{\mathbf{x}}} \log p(\tilde{\mathbf{x}})$)
- (C) The second singular value of the dataset
- (D) The classification margin

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
When $\tilde{\mathbf{x}}$ is perturbed off the data manifold, the optimal MMSE denoiser $\mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}]$ satisfies Tweedie's formula: $\mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}] - \tilde{\mathbf{x}} = \sigma^2 \nabla_{\tilde{\mathbf{x}}} \log p(\tilde{\mathbf{x}})$, pointing directly back toward the data manifold.

</details>

---

### Question 3 (Numerical)
In a **Sparse Autoencoder**, target sparsity is $\rho = 0.1$ and a hidden unit has average activation $\hat{\rho} = 0.1$. What is the KL sparsity penalty $D_{\text{KL}}(\rho \| \hat{\rho})$ for this unit?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`0`**

**Step-by-Step Explanation:**

$$
D_{\text{KL}}(0.1 \| 0.1) = 0.1 \ln\left(\frac{0.1}{0.1}\right) + 0.9 \ln\left(\frac{0.9}{0.9}\right) = 0.1(0) + 0.9(0) = 0
$$

The KL divergence is minimized (and equals $0$) iff $\hat{\rho} = \rho$.

</details>

---

### Question 4 (Numerical)
A 1-layer **Contractive Autoencoder** has a sigmoid encoder $\mathbf{h} = \sigma(W\mathbf{x} + \mathbf{b})$ with $k = 2$ hidden units and weight matrix:

$$
W = \begin{bmatrix} 1 & 2 \\ -2 & 1 \end{bmatrix}
$$

At a particular input $\mathbf{x}$, the hidden activations are $h_1 = 0.5$ and $h_2 = 0.2$. Compute the Jacobian Frobenius norm squared $\|J_f(\mathbf{x})\|_F^2$. *(Round to 4 decimal places.)*

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`0.4405`**

**Step-by-Step Explanation:**
Using $\|J_f(\mathbf{x})\|_F^2 = \sum_{j=1}^2 \big(h_j(1 - h_j)\big)^2 \|W_{j,:}\|_2^2$:
1. Row norms squared:
   - $\|W_{1,:}\|_2^2 = 1^2 + 2^2 = 5$
   - $\|W_{2,:}\|_2^2 = (-2)^2 + 1^2 = 5$
2. Sigmoid derivatives squared:
   - $(h_1(1 - h_1))^2 = (0.5 \times 0.5)^2 = (0.25)^2 = 0.0625$
   - $(h_2(1 - h_2))^2 = (0.2 \times 0.8)^2 = (0.16)^2 = 0.0256$
3. Sum:

$$
\|J_f(\mathbf{x})\|_F^2 = 0.0625(5) + 0.0256(5) = 0.3125 + 0.1280 = 0.4405
$$

</details>

---

### Question 5 (Mid-Sem Synthesis — Backprop & Optimization)
You train a 20-layer ReLU MLP with **AdamW** ($\eta = 10^{-3}$) and notice that at epoch 1, all hidden neurons in layer 10 output exact `0` for every training example. What happened and which Week 03/04 mechanism explains it?
- (A) Sigmoid saturation at $z = 0$
- (B) Dying ReLU: large negative pre-activations pushed all units into $a < 0$ where $\text{ReLU}'(a) = 0$, permanently cutting off gradients
- (C) Label smoothing caused $\hat{y} = y$
- (D) PCA subspace collapse

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
If a large gradient step (or bad initialization) pushes a ReLU neuron's bias/weights so that $\mathbf{w}^T\mathbf{h} + b < 0$ for all inputs in the dataset, its output is $0$ and its local derivative is $0$, so it receives zero gradient forever (**Dying ReLU**). LeakyReLU, GELU, or proper He initialization (Week 07) prevents this.

</details>

---

### Question 6 (Mid-Sem Synthesis — Universal Approximation)
Which statement accurately contrasts **shallow** (1-hidden-layer) MLPs vs. **deep** MLPs?
- (A) Shallow MLPs cannot approximate continuous functions on $[0, 1]^d$.
- (B) Both are universal approximators, but deep MLPs can represent certain compositional/oscillatory functions with exponentially fewer parameters than width-1 shallow MLPs.
- (C) Deep MLPs do not need nonlinear activations to be universal approximators.
- (D) Shallow MLPs always generalize better than deep MLPs.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
By Cybenko/Hornik's UAT, a 1-hidden-layer MLP is already a universal approximator, but may require exponentially many neurons $O((1/\epsilon)^d)$ or $\Omega(2^k)$ width for hierarchical functions (Telgarsky, 2016), whereas depth captures hierarchical composition efficiently.

</details>
