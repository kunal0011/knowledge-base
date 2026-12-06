# Week 09: NPTEL Quiz & Worked Solutions

> **Navigation:** [← Lecture Notes](./01-Lecture-Notes.md) | [Course Home](../README.md) | [Python Lab →](./week09_rnn_lstm.py)

### Q1 [NAT] — LSTM vs. GRU Parameter Count
An LSTM and a GRU both have input size $d = 50$ and hidden size $h = 100$ (with 1 bias per gate). Compute their parameter counts.
<details><summary>Solution</summary>LSTM: $4 \times 100 \times (100 + 50 + 1) = 400 \times 151 = \mathbf{60{,}400}$. GRU: $3 \times 100 \times (100 + 50 + 1) = 300 \times 151 = \mathbf{45{,}300}$.</details>

### Q2 [NAT] — Gradient Norm Clipping
A gradient vector $\mathbf{g} = [3, 4]$ is clipped to max L2 norm $c = 2.0$. Compute the clipped gradient $\tilde{\mathbf{g}}$.
<details><summary>Solution</summary>$\|\mathbf{g}\|_2 = \sqrt{3^2 + 4^2} = 5.0 > 2.0$. Scale by $\frac{2}{5} = 0.4$: $\tilde{\mathbf{g}} = [0.4(3), 0.4(4)] = \mathbf{[1.2, 1.6]}$.</details>
