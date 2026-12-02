# Week 03: NPTEL Quiz & Worked Solutions

> **Navigation:** [← Lecture Notes](./01-Lecture-Notes.md) | [Course Home](../README.md) | [PyTorch Lab](./week03_backprop_pytorch.py)

### Q1 [NAT] — Dense Layer Backward Pass
Given $\nabla_{\mathbf{a}} \mathcal{L} = [2, -1]^T$ and $\mathbf{h}_{\text{prev}} = [3, 4]^T$, compute $\nabla_{\mathbf{W}} \mathcal{L} = (\nabla_{\mathbf{a}} \mathcal{L})\mathbf{h}_{\text{prev}}^T$.
<details><summary>Solution</summary>$\begin{bmatrix} 6 & 8 \\ -3 & -4 \end{bmatrix}$.</details>

### Q2 [MCQ] — Why Cross-Entropy Over MSE for Classification?
Why is Cross-Entropy preferred over MSE with Sigmoid/Softmax outputs?
- A) MSE with Sigmoid has a $\sigma'(z) = \sigma(1-\sigma)$ factor that vanishes when predictions are confidently wrong; Cross-Entropy cancels $\sigma'$ leaving $\hat{y} - y$.
- B) Cross-Entropy has zero curvature.
<details><summary>Solution</summary>**A.**</details>
