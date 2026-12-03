# Chapters 10–12: PCA, Gaussian Mixture Models (EM), and SVMs

> **Reference:** Deisenroth, Faisal, Ong — *Mathematics for Machine Learning*, Ch. 10–12  
> **Companion Lab:** [ch10_12_pca_gmm_svm.py](ch10_12_pca_gmm_svm.py) | **Quiz:** [02-Quiz-and-Solutions.md](02-Quiz-and-Solutions.md)

---

## 1. Chapter 10: Principal Component Analysis (PCA)

Given centered data $\{x_n\}_{n=1}^N \subset \mathbb{R}^D$ ($\bar{x} = 0$) with data covariance matrix:

$$
S = \frac{1}{N} \sum_{n=1}^N x_n x_n^\top = \frac{1}{N} X^\top X \in \mathbb{R}^{D \times D}
$$

We seek an orthonormal basis $B \in \mathbb{R}^{D \times M}$ ($B^\top B = I_M$, $M \le D$) encoding $z_n = B^\top x_n \in \mathbb{R}^M$ and reconstructing $\tilde{x}_n = B z_n = B B^\top x_n$.

### Two Equivalent Derivations Yielding the Same Solution
1. **Maximum Variance Perspective:** Maximize the projected variance $\operatorname{tr}(B^\top S B)$ subject to $B^\top B = I_M$.
   - Using Lagrange multipliers for $M=1$: $\nabla_{b_1} (b_1^\top S b_1 + \lambda_1(1 - b_1^\top b_1)) = 0 \implies S b_1 = \lambda_1 b_1$.
2. **Minimum Reconstruction Error Perspective:** Minimize $\frac{1}{N} \sum_{n=1}^N \|x_n - B B^\top x_n\|_2^2 = \operatorname{tr}(S) - \operatorname{tr}(B^\top S B)$.

**Result:** The optimal columns of $B$ are the **top-$M$ eigenvectors** of $S$ corresponding to $\lambda_1 \ge \dots \ge \lambda_M$, and the minimum MSE is $\sum_{j=M+1}^D \lambda_j$.

### PCA in High Dimensions ($D \gg N$)
When $D \gg N$ (e.g., images or embeddings), forming $S = \frac{1}{N} X^\top X \in \mathbb{R}^{D \times D}$ costs $O(D^3)$! Instead, form the $N \times N$ Gram matrix $\frac{1}{N} X X^\top$:
If $\frac{1}{N} X X^\top v_m = \lambda_m v_m$, multiply on the left by $X^\top$:

$$
\left(\frac{1}{N} X^\top X\right) (X^\top v_m) = \lambda_m (X^\top v_m)
$$

Normalize $b_m = \frac{X^\top v_m}{\|X^\top v_m\|_2}$ to recover the exact principal axes in $O(N^3)$!

### Probabilistic PCA (PPCA)
Latent variable generative model: $z \sim \mathcal{N}(0, I_M)$, $x \mid z \sim \mathcal{N}(Wz + \mu, \sigma^2 I_D)$.
Integrating out $z$ gives marginal $p(x) = \mathcal{N}(\mu, W W^\top + \sigma^2 I_D)$. As $\sigma^2 \to 0$, MLE recovers the exact PCA subspace!

---

## 2. Chapter 11: Gaussian Mixture Models (GMMs) & the EM Algorithm

### GMM Density
A convex combination of $K$ Gaussians with mixing weights $\pi_k \ge 0$, $\sum_{k=1}^K \pi_k = 1$:

$$
p(x \mid \theta) = \sum_{k=1}^K \pi_k \, \mathcal{N}(x \mid \mu_k, \Sigma_k)
$$

Because of the $\sum_k$ inside $\log p(X \mid \theta) = \sum_{n=1}^N \log \sum_{k=1}^K \pi_k \mathcal{N}(x_n \mid \mu_k, \Sigma_k)$, there is **no closed-form MLE** (unlike a single Gaussian), and singularities occur if a component collapses onto a single point ($\Sigma_k \to 0$).

### Expectation-Maximization (EM) for GMMs
Introduce latent cluster indicator $z_n \in \{1, \dots, K\}$ with $p(z_n = k) = \pi_k$.

1. **E-Step (Compute Responsibilities $r_{nk}$):**

$$
r_{nk} = p(z_n = k \mid x_n, \theta^{(t)}) = \frac{\pi_k \mathcal{N}(x_n \mid \mu_k, \Sigma_k)}{\sum_{j=1}^K \pi_j \mathcal{N}(x_n \mid \mu_j, \Sigma_j)}
$$

2. **M-Step (Weighted MLE Updates):** Let $N_k = \sum_{n=1}^N r_{nk}$ be the effective cluster count:

$$
\mu_k^{\text{new}} = \frac{1}{N_k} \sum_{n=1}^N r_{nk} x_n, \qquad \Sigma_k^{\text{new}} = \frac{1}{N_k} \sum_{n=1}^N r_{nk} (x_n - \mu_k^{\text{new}})(x_n - \mu_k^{\text{new}})^\top, \qquad \pi_k^{\text{new}} = \frac{N_k}{N}
$$

**Monotonic Guarantee:** Every EM iteration is guaranteed not to decrease $\log p(X \mid \theta)$ via Jensen's inequality on the ELBO:

$$
\log p(X \mid \theta) = \mathcal{L}(q, \theta) + \operatorname{KL}(q(Z) \| p(Z \mid X, \theta)) \ge \mathcal{L}(q, \theta)
$$

---

## 3. Chapter 12: Classification with Support Vector Machines (SVMs)

Given binary labels $y_n \in \{-1, +1\}$ and hyperplane $f(x) = w^\top x + b$:

### Primal Soft-Margin SVM
The geometric margin to the hyperplane is $\frac{y_n(w^\top x_n + b)}{\|w\|_2}$. Setting the functional margin on support vectors to $1$ and introducing slack variables $\xi_n \ge 0$:

$$
\min_{w, b, \xi} \frac{1}{2} \|w\|_2^2 + C \sum_{n=1}^N \xi_n \quad \text{s.t.} \quad y_n (w^\top x_n + b) \ge 1 - \xi_n, \quad \xi_n \ge 0
$$

Equivalently, unconstrained **hinge loss + $\ell_2$ regularization**: $\frac{1}{2}\|w\|_2^2 + C \sum_{n=1}^N \max(0, 1 - y_n(w^\top x_n + b))$.

### Dual SVM & the Kernel Trick
Introducing dual multipliers $\alpha_n \ge 0$ for margin constraints gives:
- **Representer expansion:** $w = \sum_{n=1}^N \alpha_n y_n x_n$
- **Dual Quadratic Program:**

$$
\max_{\alpha \in \mathbb{R}^N} \sum_{n=1}^N \alpha_n - \frac{1}{2} \sum_{i=1}^N \sum_{j=1}^N \alpha_i \alpha_j y_i y_j \, k(x_i, x_j) \quad \text{s.t.} \quad 0 \le \alpha_n \le C, \quad \sum_{n=1}^N \alpha_n y_n = 0
$$

where $k(x_i, x_j) = \langle \phi(x_i), \phi(x_j) \rangle$ is any positive-definite **Mercer kernel** (e.g., RBF $k(x, z) = \exp(-\frac{\|x-z\|_2^2}{2\ell^2})$).
- **Sparsity via KKT Complementary Slackness:** Only **support vectors** (points on or inside the margin, $y_n f(x_n) \le 1$) have $\alpha_n > 0$; all strictly outside points have $\alpha_n = 0$!

### Worked Numerical 1: Hard-Margin SVM by Hand
Suppose $x_1 = [0, 0]^\top$ ($y_1 = -1$), $x_2 = [2, 0]^\top$ ($y_2 = +1$), $x_3 = [2, 2]^\top$ ($y_3 = +1$).
- Closest opposite-class pair is $x_1$ and $x_2$, separated along $x^{(1)}$ at $x^{(1)} = 1$.
- Separating hyperplane: $w_1 x^{(1)} + b = 0$ with $w_1(0) + b = -1$ and $w_1(2) + b = +1$.
- Solving: $b = -1$, $w = [1, 0]^\top$, margin $= \frac{1}{\|w\|_2} = 1$.
- Dual check: $y_1 = -1, y_2 = +1 \implies \alpha_1 = \alpha_2 = \frac{1}{2}$, $\alpha_3 = 0$, $w = -\frac{1}{2}x_1 + \frac{1}{2}x_2 = [1, 0]^\top$.

---

## 4. Connections to Production ML & Deep Learning

| Concept | Production ML / DL Application |
| :--- | :--- |
| **PCA / Whitening** | **Embedding Compression & ZCA Whitening:** Reducing 1536-d/3072-d vector-DB embeddings to 256-d while preserving $>95\%$ variance; isotropic covariance whitening removes anisotropy in LLM hidden states. |
| **EM / Latent Posteriors** | **Mixture-of-Experts (MoE) & VQ-VAE:** Soft gating probabilities $p(z=k \mid x)$ route tokens to $K$ specialized expert FFNs; EM-style load balancing prevents expert collapse. |
| **Dual Kernel Trick** | **Neural Tangent Kernel (NTK) & Attention:** Linearized infinite-width NNs behave as kernel machines with $k_{\text{NTK}}(x, z) = \langle \nabla_\theta f(x), \nabla_\theta f(z) \rangle$; softmax attention computes $\exp(q^\top k / \sqrt{d})$ as an asymmetric RBF-like kernel. |
