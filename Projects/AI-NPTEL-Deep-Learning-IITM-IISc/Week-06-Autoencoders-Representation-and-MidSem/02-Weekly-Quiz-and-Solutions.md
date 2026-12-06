# Week 06: NPTEL Quiz & Worked Solutions

> **Navigation:** [← Lecture Notes](./01-Lecture-Notes.md) | [Course Home](../README.md) | [Python Lab →](./week06_autoencoders.py)

### Q1 [MCQ] — Linear Undercomplete Autoencoder
A 1-hidden-layer linear autoencoder with $k < d$ bottleneck units trained with MSE learns weights whose decoder spans the same subspace as:
- A) k-means centroids
- B) Top-$k$ Principal Components (PCA)
- C) Random projections
<details><summary>Solution</summary>**B** (by the Eckart-Young theorem).</details>

### Q2 [NAT] — Contractive Autoencoder Penalty
A sigmoid encoder unit $h = \sigma(w_1 x_1 + w_2 x_2)$ has $h = 0.5$ and $\mathbf{w} = [4, -3]^\top$. Compute $\|\nabla_{\mathbf{x}} h\|_2^2$.
<details><summary>Solution</summary>$\nabla_{\mathbf{x}} h = h(1-h)\mathbf{w} = 0.25[4, -3] = [1.0, -0.75]$. Squared norm $= 1.0^2 + (-0.75)^2 = \mathbf{1.5625}$.</details>
