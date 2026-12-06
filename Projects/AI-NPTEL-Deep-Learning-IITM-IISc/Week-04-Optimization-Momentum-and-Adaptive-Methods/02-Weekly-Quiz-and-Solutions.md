# Week 04: NPTEL Quiz & Worked Solutions

> **Navigation:** [← Lecture Notes](./01-Lecture-Notes.md) | [Course Home](../README.md) | [Python Lab →](./week04_optimizers.py)

### Q1 [NAT] — Momentum Step Calculation
At $t=1$, $w_1 = 5.0$, $v_0 = 2.0$, $\beta = 0.9$, $\eta = 0.1$, and gradient $g_1 = 4.0$. Compute $w_2$ using classical momentum.
<details><summary>Solution</summary>$v_1 = 0.9(2.0) + 0.1(4.0) = 1.8 + 0.4 = 2.2$. Then $w_2 = 5.0 - 2.2 = \mathbf{2.8}$.</details>

### Q2 [MCQ] — Why Bias Correction in Adam?
Why does Adam divide $\mathbf{m}_t$ and $\mathbf{v}_t$ by $(1 - \beta_1^t)$ and $(1 - \beta_2^t)$?
- A) To prevent division by zero in early steps when $\mathbf{m}_0 = \mathbf{v}_0 = \mathbf{0}$ bias the moving averages toward zero.
- B) To increase weight decay over time.
<details><summary>Solution</summary>**A.**</details>
