# Chapters 13–15: Linear Factor Models, Autoencoders & Representation Learning

## 1. Beginner Intuition
Part III opens with **unsupervised representation learning**: how do we discover hidden causes $\mathbf{h}$ behind observed data $\mathbf{x}$ without labels?
- **Linear Factor Models (Ch 13):** Assume $\mathbf{x} = \mathbf{W}\mathbf{h} + \mathbf{b} + \text{noise}$ (Probabilistic PCA, Factor Analysis, ICA, Sparse Coding).
- **Autoencoders (Ch 14):** Train an encoder $\mathbf{h} = f(\mathbf{x})$ and decoder $\mathbf{r} = g(\mathbf{h})$ to reconstruct $\mathbf{x}$, while preventing the network from learning the trivial identity function!
- **Representation Learning (Ch 15):** Good representations disentangle underlying factors of variation and enable **transfer learning** and **semi-supervised learning** via distributed representations.

## 2. Core Mathematics

### 2.1 Probabilistic PCA (PPCA) & Factor Analysis
In PPCA, latent $\mathbf{h} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ and $\mathbf{x} \mid \mathbf{h} \sim \mathcal{N}(\mathbf{W}\mathbf{h} + \boldsymbol{\mu}, \sigma^2 \mathbf{I})$:
$$\mathbf{x} \sim \mathcal{N}(\boldsymbol{\mu},\; \mathbf{W}\mathbf{W}^\top + \sigma^2 \mathbf{I}).$$
As $\sigma^2 \to 0$, PPCA recovers standard PCA. **Factor Analysis** generalizes $\sigma^2 \mathbf{I}$ to a diagonal matrix $\boldsymbol{\Psi} = \text{diag}(\psi_1, \dots, \psi_d)$.

### 2.2 Regularized Autoencoders
To prevent an overcomplete autoencoder ($\dim(\mathbf{h}) \ge \dim(\mathbf{x})$) from copying $\mathbf{x}$ verbatim:
- **Sparse Autoencoder:** $L(\mathbf{x}, g(f(\mathbf{x}))) + \Omega(\mathbf{h})$ (e.g. $\lambda \|\mathbf{h}\|_1$).
- **Denoising Autoencoder (DAE):** Corrupt input $\tilde{\mathbf{x}} \sim C(\tilde{\mathbf{x}} \mid \mathbf{x})$ and minimize $\mathbb{E}[\|\mathbf{x} - g(f(\tilde{\mathbf{x}}))\|^2]$. Vincent (2011) proved the optimal DAE estimates the **score** $\nabla_{\mathbf{x}} \ln p_{\text{data}}(\mathbf{x})$!
- **Contractive Autoencoder (CAE):** Penalize the Jacobian Frobenius norm of the encoder:
  $$L_{\text{CAE}} = \|\mathbf{x} - g(f(\mathbf{x}))\|^2 + \lambda \left\|\frac{\partial \mathbf{h}}{\partial \mathbf{x}}\right\|_F^2.$$

---

## 3. Step-by-Step "Trivial" Details Explained
1. **Why is a linear undercomplete autoencoder equivalent to PCA?**
   If $f(\mathbf{x}) = \mathbf{W}_1 \mathbf{x}$ and $g(\mathbf{h}) = \mathbf{W}_2 \mathbf{h}$ with $\dim(\mathbf{h}) = k < d$ and squared error loss $\sum_i \|\mathbf{x}_i - \mathbf{W}_2 \mathbf{W}_1 \mathbf{x}_i\|^2$, the matrix $\mathbf{W}_2 \mathbf{W}_1$ has rank at most $k$. By the Eckart-Young theorem, the best rank-$k$ approximation in Frobenius norm spans the exact same subspace as the top $k$ principal components!
2. **Why does a Denoising Autoencoder learn the manifold & score?**
   If data lies on a thin manifold and we add Gaussian noise $\tilde{\mathbf{x}} = \mathbf{x} + \boldsymbol{\epsilon}$, then $\tilde{\mathbf{x}}$ falls *off* the manifold. To reconstruct $\mathbf{x}$, the DAE must learn a vector field $g(f(\tilde{\mathbf{x}})) - \tilde{\mathbf{x}}$ pointing straight back toward high-density regions — which is proportional to $\nabla_{\tilde{\mathbf{x}}} \ln p(\tilde{\mathbf{x}})$!
3. **Why do distributed representations beat one-hot / clustering?**
   A clustering model with $k$ centroids can only represent $O(k)$ distinct regions. A distributed representation with $n$ binary/continuous features can represent $O(2^n)$ distinct concepts using only $O(n)$ parameters!
