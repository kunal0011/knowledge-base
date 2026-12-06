# Week 01: NPTEL Quiz & Worked Solutions

> **Navigation:** [← Lecture Notes](./01-Lecture-Notes.md) | [Course Home](../README.md) | [Python Lab →](./week01_perceptron.py)

### Q1 [NAT] — Perceptron Mistake Bound
A linearly separable dataset in $\mathbb{R}^2$ has maximum norm $R = 5$ and geometric margin $\gamma = 0.5$. What is the maximum number of mistakes Rosenblatt's Perceptron can make?
<details><summary>Solution</summary>By Novikoff's Theorem, mistakes $\le (R/\gamma)^2 = (5 / 0.5)^2 = 10^2 = \mathbf{100}$.</details>

### Q2 [NAT] — Single Perceptron Update
With $\mathbf{w} = [1, -1]^\top$, $b = 0$, $\eta = 1$, input $\mathbf{x} = [2, 3]^\top$ has true label $y = +1$. Compute the updated $\mathbf{w}_{\text{new}}$.
<details><summary>Solution</summary>$\mathbf{w}^\top \mathbf{x} + b = 2 - 3 = -1 \le 0$ (misclassified!). Update: $\mathbf{w}_{\text{new}} = [1, -1]^\top + 1 \cdot (+1)[2, 3]^\top = \mathbf{[3, 2]^\top}$, $b_{\text{new}} = 1$.</details>

### Q3 [MCQ] — Linear Separability of Boolean Functions
For $n = 2$ binary inputs, how many of the $2^{2^2} = 16$ Boolean functions are **not** linearly separable?
- A) 0
- B) 2 (XOR and XNOR)
- C) 4
- D) 8
<details><summary>Solution</summary>**B** — only XOR and XNOR are not linearly separable out of the 16 2-variable Boolean functions.</details>
