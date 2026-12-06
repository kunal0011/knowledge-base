# Week 02: NPTEL Quiz & Worked Solutions

> **Navigation:** [← Lecture Notes](./01-Lecture-Notes.md) | [Course Home](../README.md) | [Python Lab →](./week02_mlp_activations.py)

### Q1 [NAT] — Sigmoid Derivative Maximum
What is the maximum value of $\sigma'(z) = \sigma(z)(1-\sigma(z))$?
<details><summary>Solution</summary>At $z = 0$, $\sigma(0) = 0.5$, so $\sigma'(0) = 0.5 \times 0.5 = \mathbf{0.25}$.</details>

### Q2 [NAT] — Counting Parameters in an MLP
A 3-layer MLP has input dim $10$, hidden layer 1 of $20$ units, hidden layer 2 of $15$ units, and $4$ output classes (with biases in every layer). Compute the total trainable parameters.
<details><summary>Solution</summary>$(10\times 20 + 20) + (20\times 15 + 15) + (15\times 4 + 4) = 220 + 315 + 64 = \mathbf{599}$.</details>
