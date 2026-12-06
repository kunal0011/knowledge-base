# Week 10: NPTEL Quiz & Worked Solutions

> **Navigation:** [← Lecture Notes](./01-Lecture-Notes.md) | [Course Home](../README.md) | [Python Lab →](./week10_transformers.py)

### Q1 [NAT] — Scaled Dot-Product Attention
Given $d_k = 16$, $\mathbf{q} = [4, 0, \dots, 0]$, $\mathbf{k}_1 = [1, 0, \dots, 0]$, $\mathbf{k}_2 = [0, 1, \dots, 0]$, $\mathbf{v}_1 = [10, 0]$, $\mathbf{v}_2 = [0, 20]$: compute the attention output.
<details><summary>Solution</summary>Logits: $\frac{\mathbf{q}\cdot\mathbf{k}_1}{\sqrt{16}} = \frac{4}{4} = 1.0$, $\frac{\mathbf{q}\cdot\mathbf{k}_2}{4} = 0.0$. Softmax$([1, 0]) = [0.73106, 0.26894]$. Output $= 0.73106[10, 0] + 0.26894[0, 20] = \mathbf{[7.3106, 5.3788]}$.</details>

### Q2 [MCQ] — Path Length Between Any Two Tokens
In a Transformer Self-Attention layer, what is the maximum path length between any two token positions $i$ and $j$ in a sequence of length $T$?
- A) $O(T)$
- B) $O(\log T)$
- C) $O(1)$
<details><summary>Solution</summary>**C** — every token directly attends to every other token in 1 hop.</details>
