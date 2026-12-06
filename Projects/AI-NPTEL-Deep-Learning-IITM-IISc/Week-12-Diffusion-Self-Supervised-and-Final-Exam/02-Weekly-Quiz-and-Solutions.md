# Week 12: NPTEL Quiz & Worked Solutions

> **Navigation:** [← Lecture Notes](./01-Lecture-Notes.md) | [Course Home](../README.md) | [Python Lab →](./week12_diffusion_ssl.py)

### Q1 [NAT] — DDPM $\bar{\alpha}_t$
Given $\beta_1 = 0.2$ and $\beta_2 = 0.25$, compute $\bar{\alpha}_2$.
<details><summary>Solution</summary>$\alpha_1 = 0.8$, $\alpha_2 = 0.75 \implies \bar{\alpha}_2 = 0.8 \times 0.75 = \mathbf{0.60}$.</details>

### Q2 [NAT] — InfoNCE Contrastive Loss
Positive cosine similarity $= 0.8$, one negative cosine similarity $= 0.2$, temperature $\tau = 0.5$. Compute $\mathcal{L}_{\text{InfoNCE}}$.
<details><summary>Solution</summary>Logits: $0.8/0.5 = 1.6$ and $0.2/0.5 = 0.4$. Loss $= -\ln \frac{e^{1.6}}{e^{1.6} + e^{0.4}} = \ln(1 + e^{-1.2}) = \mathbf{0.26328}$ nats.</details>
