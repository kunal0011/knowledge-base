# Week 12: Diffusion Models, Self-Supervised Learning & Final Review

> **Navigation:** [← Week 11](../Week-11-Deep-Generative-Models-VAEs-and-GANs/01-Lecture-Notes.md) | [Course Home](../README.md) | [Quiz & Solutions →](./02-Weekly-Quiz-and-Solutions.md) | [Python Lab →](./week12_diffusion_ssl.py)

## 1. Beginner Intuition
- **Diffusion Models (DDPM):** Corrupt data gradually with Gaussian noise over $T$ steps, then train a U-Net / DiT to predict the noise $\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)$ and denoise step by step.
- **Self-Supervised Learning (SimCLR / CLIP):** Learn rich representations without human labels by pulling **positive pairs** (two augmentations of the same image, or matched `(image, caption)`) together and pushing **negative pairs** apart via **InfoNCE**.

## 2. Core Mathematics

### 2.1 DDPM Forward Process & Noise Prediction Loss
$$\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\,\mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t}\,\boldsymbol{\epsilon}, \qquad \bar{\alpha}_t = \prod_{s=1}^t (1 - \beta_s),$$
$$\mathcal{L}_{\text{simple}} = \mathbb{E}_{t, \mathbf{x}_0, \boldsymbol{\epsilon}}\!\left[\|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)\|^2\right].$$

### 2.2 Contrastive InfoNCE Loss (SimCLR / CLIP)
For query $\mathbf{z}_i$, positive key $\mathbf{z}_i^+$, negatives $\{\mathbf{z}_j^-\}$, cosine similarity $\text{sim}(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u}^\top \mathbf{v}}{\|\mathbf{u}\|\|\mathbf{v}\|}$, and temperature $\tau$:
$$\mathcal{L}_{\text{InfoNCE}} = -\ln \frac{\exp(\text{sim}(\mathbf{z}_i, \mathbf{z}_i^+)/\tau)}{\exp(\text{sim}(\mathbf{z}_i, \mathbf{z}_i^+)/\tau) + \sum_{j} \exp(\text{sim}(\mathbf{z}_i, \mathbf{z}_j^-)/\tau)}.$$

---

## 3. Step-by-Step "Trivial" Details Explained
1. **Why is InfoNCE just $(K+1)$-way Cross-Entropy?**
   Because $\text{sim}(\mathbf{z}_i, \mathbf{z}_j)/\tau$ are the logits of a $(K+1)$-class classifier where class $0$ is the true positive match $\mathbf{z}_i^+$!
2. **Why does temperature $\tau$ matter in CLIP/SimCLR?**
   Smaller $\tau$ (e.g. $0.07$) sharpens softmax, focusing gradients on **hard negatives** (samples that look similar to the anchor)!
