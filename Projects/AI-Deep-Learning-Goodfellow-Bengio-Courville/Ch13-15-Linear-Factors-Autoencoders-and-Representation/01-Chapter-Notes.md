# Chapters 13–15: Linear Factor Models, Autoencoders & Representation Learning

| Field | Details |
|---|---|
| **Module** | [Deep Learning — Goodfellow, Bengio & Courville](../README.md) |
| **Book Chapters** | Part III, Chapters 13–15 (Linear Factor Models, Autoencoders, Representation Learning) |
| **Prerequisites** | [Ch 6–8: Feedforward, Regularization & Optimization](../Ch06-08-Feedforward-Regularization-and-Optimization/01-Chapter-Notes.md), [Linear Algebra](../../AI-Linear-Algebra-Gilbert-Strang/README.md) |
| **Companion Lab** | [ch13_15_autoencoders.py](ch13_15_autoencoders.py) |
| **Solved Numericals** | [02-Solved-Numericals.md](02-Solved-Numericals.md) |
| **Key Concepts** | PPCA, Factor Analysis, ICA, undercomplete vs. overcomplete autoencoders, Denoising Autoencoder (DAE), Contractive Autoencoder (CAE), distributed representations |

---

## 1. Chapter Overview & Visual Architecture

Part III opens with **unsupervised representation learning**: discovering hidden explanatory factors $\mathbf{h} \in \mathbb{R}^k$ from unlabeled observations $\mathbf{x} \in \mathbb{R}^d$. Chapter 13 introduces linear generative factor models (PPCA, Factor Analysis, ICA), Chapter 14 generalizes them to nonlinear regularized autoencoders that learn data manifolds without collapsing to the identity map, and Chapter 15 explains why distributed, disentangled representations power transfer and semi-supervised learning.

```mermaid
flowchart LR
    X["Input x in R^d"] -->|"Corrupt x_tilde ~ C(x_tilde given x)"| ENC["Encoder f(x_tilde) -> h in R^k"]
    ENC -->|"Jacobian / Sparsity Penalty"| DEC["Decoder g(h) -> r in R^d"]
    DEC --> LOSS["Reconstruction Loss Norm(x - r)^2 + Omega(h, J)"]
```

---

## 2. Beginner Intuition ("Why This Exists")

- **Linear Factor Models (Ch 13):** Assume $\mathbf{x} = \mathbf{W}\mathbf{h} + \mathbf{b} + \text{noise}$ (Probabilistic PCA, Factor Analysis, ICA, Sparse Coding).
- **Autoencoders (Ch 14):** Train an encoder $\mathbf{h} = f(\mathbf{x})$ and decoder $\mathbf{r} = g(\mathbf{h})$ to reconstruct $\mathbf{x}$, while preventing the network from learning the trivial identity function!
- **Representation Learning (Ch 15):** Good representations disentangle underlying factors of variation and enable **transfer learning** and **semi-supervised learning** via distributed representations.

---

## 3. Core Mathematics & Derivations

### 3.1 Probabilistic PCA (PPCA) & Factor Analysis

In PPCA, latent $\mathbf{h} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_k)$ ($\mathbf{h} \in \mathbb{R}^k$) and $\mathbf{x} \mid \mathbf{h} \sim \mathcal{N}(\mathbf{W}\mathbf{h} + \mathbf{\mu}, \sigma^2 \mathbf{I}_d)$ with $\mathbf{W} \in \mathbb{R}^{d \times k}$ and $\mathbf{\mu} \in \mathbb{R}^d$:

$$
\mathbf{x} \sim \mathcal{N}(\mathbf{\mu},\; \mathbf{W}\mathbf{W}^\top + \sigma^2 \mathbf{I}_d), \qquad \mathbf{C} = \mathbf{W}\mathbf{W}^\top + \sigma^2 \mathbf{I}_d \in \mathbb{R}^{d \times d}.
$$

As $\sigma^2 \to 0$, PPCA recovers standard PCA. **Factor Analysis** generalizes $\sigma^2 \mathbf{I}_d$ to a diagonal matrix $\mathbf{\Psi} = \text{diag}(\psi_1, \dots, \psi_d)$.

### 3.2 Regularized Autoencoders

To prevent an overcomplete autoencoder ($\dim(\mathbf{h}) \ge \dim(\mathbf{x})$) from copying $\mathbf{x}$ verbatim:
- **Sparse Autoencoder:** $L(\mathbf{x}, g(f(\mathbf{x}))) + \Omega(\mathbf{h})$ (e.g., $\lambda \Vert \mathbf{h} \Vert_1$).
- **Denoising Autoencoder (DAE):** Corrupt input $\tilde{\mathbf{x}} \sim C(\tilde{\mathbf{x}} \mid \mathbf{x})$ and minimize $\mathbb{E}[\Vert \mathbf{x} - g(f(\tilde{\mathbf{x}})) \Vert_2^2]$. Vincent (2011) proved the optimal DAE estimates the **score** $\nabla_{\mathbf{x}} \ln p_{\text{data}}(\mathbf{x})$.
- **Contractive Autoencoder (CAE):** Penalize the Jacobian Frobenius norm of the encoder $\mathbf{J}_f(\mathbf{x}) = \frac{\partial \mathbf{h}}{\partial \mathbf{x}} \in \mathbb{R}^{k \times d}$:

$$
L_{\text{CAE}} = \Vert \mathbf{x} - g(f(\mathbf{x})) \Vert_2^2 + \lambda \left\Vert \frac{\partial \mathbf{h}}{\partial \mathbf{x}} \right\Vert_F^2.
$$

### 3.3 Step-by-Step "Trivial" Details Explained

1. **Why is a linear undercomplete autoencoder equivalent to PCA?**
   If $f(\mathbf{x}) = \mathbf{W}_1 \mathbf{x}$ ($\mathbf{W}_1 \in \mathbb{R}^{k \times d}$) and $g(\mathbf{h}) = \mathbf{W}_2 \mathbf{h}$ ($\mathbf{W}_2 \in \mathbb{R}^{d \times k}$) with $\dim(\mathbf{h}) = k < d$ and squared error loss $\sum_i \Vert \mathbf{x}_i - \mathbf{W}_2 \mathbf{W}_1 \mathbf{x}_i \Vert_2^2$, the matrix $\mathbf{W}_2 \mathbf{W}_1$ has rank at most $k$. By the Eckart-Young theorem, the best rank-$k$ approximation in Frobenius norm spans the exact same subspace as the top $k$ principal components!
2. **Why does a Denoising Autoencoder learn the manifold & score?**
   If data lies on a thin manifold and we add Gaussian noise $\tilde{\mathbf{x}} = \mathbf{x} + \mathbf{\epsilon}$, then $\tilde{\mathbf{x}}$ falls *off* the manifold. To reconstruct $\mathbf{x}$, the DAE must learn a vector field $g(f(\tilde{\mathbf{x}})) - \tilde{\mathbf{x}}$ pointing straight back toward high-density regions — which is proportional to $\nabla_{\tilde{\mathbf{x}}} \ln p(\tilde{\mathbf{x}})$!
3. **Why do distributed representations beat one-hot / clustering?**
   A clustering model with $k$ centroids can only represent $O(k)$ distinct regions. A distributed representation with $n$ binary/continuous features can represent $O(2^n)$ distinct concepts using only $O(n)$ parameters!

---

## 4. Algorithms, Failure Modes & Edge Cases

### 4.1 Contractive Autoencoder Jacobian Computation

For a single-hidden-layer sigmoid encoder $\mathbf{h} = \sigma(\mathbf{W}\mathbf{x} + \mathbf{b})$ with $\mathbf{W} \in \mathbb{R}^{k \times d}$:
1. Compute $\mathbf{h} \in (0, 1)^k$.
2. Compute per-unit derivative $h_j(1 - h_j)$.
3. Evaluate $\left\Vert \frac{\partial \mathbf{h}}{\partial \mathbf{x}} \right\Vert_F^2 = \sum_{j=1}^k \big(h_j(1 - h_j)\big)^2 \Vert \mathbf{W}_{j,:} \Vert_2^2$.

### 4.2 Failure Modes & Edge Cases

- **Identity-Map Collapse:** An overcomplete autoencoder (or even an undercomplete one with high-capacity nonlinear encoder/decoder) can memorize training examples into a 1D index if unregularized.
- **Rotational Non-Identifiability in PPCA/FA:** For any orthogonal matrix $\mathbf{R} \in \mathbb{R}^{k \times k}$, $(\mathbf{W}\mathbf{R})(\mathbf{W}\mathbf{R})^\top = \mathbf{W}\mathbf{W}^\top$, so Gaussian latent factors are only identifiable up to rotation; ICA breaks this symmetry via non-Gaussian priors.
- **Noise Scale Sensitivity in DAEs:** Too little noise $\sigma$ fails to force manifold learning; too much noise destroys local structure and blurs reconstructions.
- **Zero-Variance Collapse in Factor Analysis (Heywood Cases):** Without positivity bounds on $\psi_i$, MLE can drive $\psi_i \to 0$, making $\mathbf{C}$ ill-conditioned.

---

## 5. Lab & Companion Walkthrough

- **Companion Lab ([ch13_15_autoencoders.py](ch13_15_autoencoders.py)):** Computes the PPCA marginal covariance $\mathbf{C} = \mathbf{W}\mathbf{W}^\top + \sigma^2\mathbf{I}_2$ and its eigenvalues, and evaluates the Contractive Autoencoder Jacobian Frobenius penalty $\Vert \partial h / \partial \mathbf{x} \Vert_F^2$.
- **Solved Numericals ([02-Solved-Numericals.md](02-Solved-Numericals.md)):** Verifies the PPCA eigenvalue spectrum and works out the exact sigmoid encoder Jacobian norm by hand.

---

## 6. Summary, Key Takeaways & Navigation

- **Linear factor models generalize PCA:** PPCA and Factor Analysis turn dimensionality reduction into probabilistic density estimation.
- **Regularized autoencoders avoid trivial copying:** Sparsity, denoising, and contractive Jacobian penalties force $\mathbf{h}$ to capture the data manifold.
- **Denoising estimates the score:** Optimal DAE reconstruction vectors point along $\nabla_{\mathbf{x}} \ln p_{\text{data}}(\mathbf{x})$, foreshadowing modern score-based diffusion models.
- **Distributed representations scale exponentially:** $n$ compositional features represent $O(2^n)$ concepts with $O(n)$ parameters.

← [Previous: Ch 11–12 Practical Methodology & Applications](../Ch11-12-Methodology-and-Applications/01-Chapter-Notes.md) | [Module Index](../README.md) | [Next: Ch 16–18 Graphical Models, MCMC & Partition Functions](../Ch16-18-Structured-Probabilistic-Models-and-Inference/01-Chapter-Notes.md) →
