# Week 06: Autoencoders, Representation Learning & Mid-Sem Review

> **Navigation:** [← Week 05](../Week-05-Regularization-Initialization-and-Normalization/01-Lecture-Notes.md) | [Course Home](../README.md) | [Quiz & Solutions →](./02-Weekly-Quiz-and-Solutions.md) | [Python Lab →](./week06_autoencoders.py)

## 1. Beginner Intuition
**Autoencoders** learn compressed, meaningful representations $\mathbf{h} = f(\mathbf{x})$ without labels by reconstructing $\hat{\mathbf{x}} = g(\mathbf{h}) \approx \mathbf{x}$. To stop the network from simply copying $\mathbf{x}$ verbatim, we constrain the bottleneck or regularize the hidden code.

## 2. Core Mathematics
1. **Undercomplete AE ($\dim(\mathbf{h}) < \dim(\mathbf{x})$):** With linear activations and MSE loss, spans the exact **top-$k$ PCA subspace**!
2. **Sparse AE:** $\mathcal{L} = \|\mathbf{x} - \hat{\mathbf{x}}\|^2 + \beta \sum_j D_{\text{KL}}(\rho \,\|\, \hat{\rho}_j)$ (forces average hidden activation $\hat{\rho}_j \approx \rho \ll 1$).
3. **Denoising AE (DAE):** Reconstruct clean $\mathbf{x}$ from corrupted $\tilde{\mathbf{x}} \sim q(\tilde{\mathbf{x}}\mid\mathbf{x})$ — learns the data manifold & score field!
4. **Contractive AE (CAE):** $\mathcal{L} = \|\mathbf{x} - \hat{\mathbf{x}}\|^2 + \lambda \|\mathbf{J}_f(\mathbf{x})\|_F^2$ (makes encoder insensitive to off-manifold perturbations).

---

## 3. Step-by-Step "Trivial" Details Explained
1. **Why can't an overcomplete autoencoder ($\dim(\mathbf{h}) \ge \dim(\mathbf{x})$) be trained with pure MSE?**
   Without sparsity, noise corruption, or a Jacobian penalty, it can trivially learn the identity matrix $\mathbf{W}_{\text{enc}} = \mathbf{I}, \mathbf{W}_{\text{dec}} = \mathbf{I}$ with zero loss and zero useful feature extraction!
2. **Mid-Sem Checklist (Weeks 1–6):** Perceptron mistake bound $(R/\gamma)^2$ $\to$ Sigmoid/ReLU derivatives $\to$ Matrix Backprop $\to$ Momentum/Adam $\to$ He init & BatchNorm $\to$ Autoencoders/PCA equivalence.
