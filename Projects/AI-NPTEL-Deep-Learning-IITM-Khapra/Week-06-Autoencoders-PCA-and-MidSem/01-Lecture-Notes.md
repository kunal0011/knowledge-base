# Week 06: Autoencoders, Relation to PCA, Denoising/Sparse AEs, and Mid-Sem Review

> **Course:** Deep Learning (IIT Madras — Prof. Mitesh Khapra NPTEL Style)  
> **Prerequisites:** [Week 05: Regularization & Bias-Variance](../Week-05-Regularization-and-Bias-Variance/01-Lecture-Notes.md)  
> **Companion Lab:** [week06_autoencoder_pytorch.py](week06_autoencoder_pytorch.py)

---

## 1. Intuition & Motivation (101 Story)

Suppose you have 100,000 unlabeled $28 \times 28$ handwritten digit images (784 pixels each), and no labels. Can a neural network discover on its own that digits actually live on a much lower-dimensional manifold (e.g., stroke thickness, tilt, digit identity — ~10–20 factors)?

An **Autoencoder (AE)** learns a compressed representation (**bottleneck**) by trying to **reconstruct its own input**:

$$
\mathbf{x} \xrightarrow{\text{Encoder } f_\theta} \mathbf{z} \in \mathbb{R}^k \xrightarrow{\text{Decoder } g_\phi} \hat{\mathbf{x}} \approx \mathbf{x}
$$

If $k \ll d$ (**undercomplete**), the network *cannot* simply copy $\mathbf{x}$ pixel-by-pixel; it is forced to discover the most informative features of the data! What if $k \ge d$ (**overcomplete**)? Then we add regularization—**Denoising** (corrupt $\mathbf{x} \to \tilde{\mathbf{x}}$ and reconstruct clean $\mathbf{x}$), **Sparse** (KL penalty on hidden activations), or **Contractive** (Frobenius norm of encoder Jacobian)—so it still learns meaningful structure instead of the identity function.

---

## 2. Key Idea & Geometric Interpretation

### 2.1 Linear Autoencoder = PCA Subspace
If both the encoder $\mathbf{z} = W_e \mathbf{x}$ and decoder $\hat{\mathbf{x}} = W_d \mathbf{z}$ are **linear** (with zero-mean data $\mathbf{x}$ and MSE loss), the optimal autoencoder spans the **exact same $k$-dimensional subspace** as the top-$k$ eigenvectors of the data covariance matrix (**Principal Component Analysis / PCA**)!
- **Crucial subtlety:** Unlike PCA's orthogonal, variance-ordered basis $\mathbf{u}_1, \dots, \mathbf{u}_k$, a linear autoencoder's columns $W_d$ can be any invertible rotation/scaling $W_d = U_k R$ of that subspace.
- Adding **nonlinear activations** (Sigmoid/ReLU) in deep autoencoders bends that flat hyperplane into a **curved manifold**!

### 2.2 Manifold Hypothesis & Denoising Autoencoders (Vincent et al., 2008)
Real-world data (images, speech, text) concentrates near a low-dimensional **manifold** embedded in $\mathbb{R}^d$.
If you add Gaussian noise $\tilde{\mathbf{x}} = \mathbf{x} + \boldsymbol{\epsilon}$ to a data point $\mathbf{x}$, $\tilde{\mathbf{x}}$ is knocked *off* the manifold. Training a **Denoising Autoencoder (DAE)** to map $\tilde{\mathbf{x}} \mapsto \mathbf{x}$ forces $g(f(\tilde{\mathbf{x}})) - \tilde{\mathbf{x}}$ to learn a **vector field pointing orthogonally back toward the data manifold**—which is mathematically proportional to the **score function** $\nabla_{\tilde{\mathbf{x}}} \log p(\tilde{\mathbf{x}})$ (connecting directly to Week 12 Diffusion Models!).

---

## 3. Mathematical Formulation & Complete Derivations

### 3.1 Proof: Linear Autoencoder Recovers PCA Subspace (Eckart-Young-Mirsky)
Let $X \in \mathbb{R}^{d \times N}$ be the centered data matrix ($\frac{1}{N}\sum_i \mathbf{x}_i = \mathbf{0}$). A linear autoencoder without bias solves:

$$
\min_{W_d \in \mathbb{R}^{d \times k},\, W_e \in \mathbb{R}^{k \times d}} \; \|X - W_d W_e X\|_F^2
$$

Let $A = W_d W_e \in \mathbb{R}^{d \times d}$. Since $W_e$ maps into $\mathbb{R}^k$, $\text{rank}(A) \le k$, so $AX$ has rank at most $k$.
By the **Eckart-Young-Mirsky Theorem**, if $X = U \Sigma V^T$ is the SVD of $X$ (with singular values $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_d \ge 0$), the best rank-$k$ approximation $\hat{X}_k$ minimizing $\|X - \hat{X}_k\|_F^2$ is:

$$
\hat{X}_k = U_k \Sigma_k V_k^T = U_k U_k^T X
$$

where $U_k \in \mathbb{R}^{d \times k}$ contains the top-$k$ left singular vectors of $X$ (which are the top-$k$ eigenvectors of the sample covariance $\frac{1}{N}XX^T$).
Setting $W_d = U_k R$ and $W_e = R^{-1} U_k^T$ for any invertible $k \times k$ matrix $R$ gives $W_d W_e X = U_k U_k^T X$, achieving the **global minimum** of the linear autoencoder objective!

### 3.2 Sparse Autoencoder (KL Penalty)
Even if hidden width $k > d$ (overcomplete), we force each hidden neuron $j$ to fire rarely by penalizing its average activation $\hat{\rho}_j = \frac{1}{N}\sum_{i=1}^N h_j(\mathbf{x}^{(i)})$ against a small target sparsity $\rho$ (e.g., $\rho = 0.05$):

$$
\mathcal{L}_{\text{sparse}} = \mathcal{L}_{\text{recon}} + \beta \sum_{j=1}^k D_{\text{KL}}\big(\rho \,\|\, \hat{\rho}_j\big)
$$

where the Bernoulli KL divergence is:

$$
D_{\text{KL}}(\rho \| \hat{\rho}_j) = \rho \log \frac{\rho}{\hat{\rho}_j} + (1 - \rho)\log \frac{1 - \rho}{1 - \hat{\rho}_j}
$$

### 3.3 Contractive Autoencoder (Rifai et al., 2011)
Instead of corrupting inputs explicitly, a **Contractive Autoencoder (CAE)** penalizes the sensitivity of the latent code $\mathbf{h} = f(\mathbf{x})$ to small input perturbations via the Frobenius norm of the encoder Jacobian $J_f(\mathbf{x}) = \frac{\partial \mathbf{h}}{\partial \mathbf{x}}$:

$$
\mathcal{L}_{\text{CAE}} = \| \mathbf{x} - g(f(\mathbf{x})) \|_2^2 + \lambda \| J_f(\mathbf{x}) \|_F^2, \qquad \| J_f(\mathbf{x}) \|_F^2 = \sum_{i, j} \left(\frac{\partial h_j}{\partial x_i}\right)^2
$$

For a sigmoid encoder $\mathbf{h} = \sigma(W\mathbf{x} + \mathbf{b})$, $\frac{\partial h_j}{\partial x_i} = h_j(1 - h_j)W_{ji}$, so:

$$
\|J_f(\mathbf{x})\|_F^2 = \sum_{j=1}^k \big(h_j(1 - h_j)\big)^2 \sum_{i=1}^d W_{ji}^2
$$

This forces $\mathbf{h}$ to be invariant along directions *orthogonal* to the data manifold while preserving variations *along* the manifold.

---

## 4. Research Context & Landmark Papers

| Paper | Authors & Year | Key Contribution |
| :--- | :--- | :--- |
| **Reducing the Dimensionality of Data with Neural Networks** | Hinton & Salakhutdinov (2006) | Showed deep nonlinear autoencoders outperform PCA for compression & retrieval. |
| **Extracting and Composing Robust Features with Denoising Autoencoders** | Vincent et al. (2008) | Framed representation learning as denoising corrupted inputs back to the manifold. |
| **Contractive Auto-Encoders** | Rifai et al. (2011) | Regularized the encoder Jacobian $\|J_f(\mathbf{x})\|_F^2$ for local manifold invariance. |

---

## 5. Worked Numericals

### Numerical 1: Sparse Autoencoder KL Penalty
Suppose target sparsity is $\rho = 0.05$ and a hidden unit has empirical average activation $\hat{\rho}_j = 0.20$. Compute $D_{\text{KL}}(\rho \| \hat{\rho}_j)$ (using natural log).

**Solution:**

$$
\begin{aligned}
D_{\text{KL}}(0.05 \| 0.20) &= 0.05 \ln\left(\frac{0.05}{0.20}\right) + 0.95 \ln\left(\frac{0.95}{0.80}\right) \\
&= 0.05 \ln(0.25) + 0.95 \ln(1.1875) \\
&\approx 0.05(-1.3863) + 0.95(0.1719) \\
&= -0.0693 + 0.1633 = 0.0940 \text{ nats}
\end{aligned}
$$

### Numerical 2: Contractive Penalty for a 1-Hidden-Unit Sigmoid Encoder
Let $h = \sigma(w_1 x_1 + w_2 x_2 + b)$ with $W = [3, 4]$, and at input $\mathbf{x}$ we observe $h = 0.5$. Compute $\|J_f(\mathbf{x})\|_F^2$.

**Solution:**
1. $\sigma'(a) = h(1 - h) = 0.5(1 - 0.5) = 0.25$.
2. $\|W\|_2^2 = 3^2 + 4^2 = 9 + 16 = 25$.
3. $\|J_f(\mathbf{x})\|_F^2 = (h(1 - h))^2 \|W\|_2^2 = (0.25)^2 \times 25 = 0.0625 \times 25 = 1.5625$.

---

### Numerical 3: Linear Autoencoder Non-Uniqueness Check

Let PCA top-1 eigenvector be $\mathbf{u}_1 = [0.6, 0.8]^T$. Verify that $W_d = 5\mathbf{u}_1 = [3, 4]^T$ and $W_e = \frac{1}{5}\mathbf{u}_1^T = [0.12, 0.16]$ reconstruct $\mathbf{x} = [5, 0]^T$ identically to $\mathbf{u}_1\mathbf{u}_1^T \mathbf{x}$.

**Solution:**
- Standard PCA projection: $\mathbf{u}_1(\mathbf{u}_1^T\mathbf{x}) = [0.6, 0.8]^T(3.0) = [1.8, 2.4]^T$.
- Rescaled Linear AE: $z = W_e\mathbf{x} = 0.12(5) = 0.6 \implies \hat{\mathbf{x}} = W_d z = [3, 4]^T(0.6) = \mathbf{[1.8, 2.4]^T}$ (identical reconstruction!).

### Numerical 4: Denoising Autoencoder Score Direction

A 1D clean data point is $x = 5.0$, corrupted with noise $\epsilon = +0.4$ to $\tilde{x} = 5.4$ ($\sigma = 0.4$). What is the ideal DAE target residual $x - \tilde{x}$, and how does it compare to $\sigma^2 \nabla_{\tilde{x}} \log q(\tilde{x} \mid x)$?

**Solution:**
Residual $x - \tilde{x} = 5.0 - 5.4 = \mathbf{-0.4}$ (pushes left back toward the manifold at $5.0$), matching $\sigma^2 \big(-\frac{\tilde{x} - x}{\sigma^2}\big) = -(5.4 - 5.0) = -0.4$.

---

## 6. Mid-Sem Synthesis & Common Pitfalls

- **Pitfall 1 — Identity Copying in Overcomplete Autoencoders:** Without a bottleneck ($k < d$) or regularization (Denoising / Sparse / Contractive), an AE learns $g(f(\mathbf{x})) = \mathbf{x}$ with zero reconstruction loss and zero useful features.
- **Pitfall 2 — Weeks 01–06 Mid-Sem Arc:** Perceptron $\to$ Sigmoid & UAT $\to$ Backprop (VJPs) $\to$ Momentum/AdamW $\to$ Bias-Variance & Regularization $\to$ Unsupervised Autoencoders.

**Checklist:**
- [ ] Explain the exact equivalence (and basis-rotation difference) between Linear AE and PCA.
- [ ] Compute Bernoulli KL sparsity and Contractive Jacobian penalties by hand.
- [ ] Run [week06_autoencoder_pytorch.py](week06_autoencoder_pytorch.py) to compare Linear AE vs. PCA and Denoising AE.
