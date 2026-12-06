# Week 08: NPTEL Quiz & Worked Solutions

> **Navigation:** [← Lecture Notes](./01-Lecture-Notes.md) | [Course Home](../README.md) | [Python Lab →](./week08_modern_cnn.py)

### Q1 [NAT] — Depthwise-Separable Convolution Cost Ratio
For $K = 3$, $C_{\text{in}} = 64$, $C_{\text{out}} = 128$, compute the parameter count of a standard $3\times 3$ Conv (no bias) vs. a Depthwise-Separable Conv.
<details><summary>Solution</summary>Standard: $3\times 3\times 64\times 128 = \mathbf{73{,}728}$. Depthwise-Separable: $(3\times 3\times 64) + (1\times 1\times 64\times 128) = 576 + 8{,}192 = \mathbf{8{,}768}$ ($\approx 8.41\times$ fewer parameters!).</details>

### Q2 [MCQ] — Why Global Average Pooling (GAP) Replaced FC Layers
Why did ResNet/Inception replace VGG's large $7\times 7\times 512 \to 4096$ FC layers with Global Average Pooling?
- A) GAP has zero learnable parameters, drastically reducing overfitting and parameter count, and works for arbitrary input spatial resolutions.
- B) GAP increases parameter count.
<details><summary>Solution</summary>**A.**</details>
