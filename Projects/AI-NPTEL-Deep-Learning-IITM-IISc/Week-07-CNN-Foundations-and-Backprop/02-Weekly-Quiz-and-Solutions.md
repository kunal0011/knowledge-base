# Week 07: NPTEL Quiz & Worked Solutions

> **Navigation:** [← Lecture Notes](./01-Lecture-Notes.md) | [Course Home](../README.md) | [Python Lab →](./week07_cnn_conv.py)

### Q1 [NAT] — Output Volume & Parameter Count
Input volume $64 \times 64 \times 3$. Apply $32$ filters of size $3 \times 3$, stride $S=2$, padding $P=1$. What is the output spatial height $H_{\text{out}}$ and total parameters?
<details><summary>Solution</summary>$H_{\text{out}} = \lfloor (64 + 2(1) - 3)/2 \rfloor + 1 = \lfloor 63/2 \rfloor + 1 = 31 + 1 = \mathbf{32}$ (output $32 \times 32 \times 32$). Parameters $= (3\times 3\times 3 + 1) \times 32 = 28 \times 32 = \mathbf{896}$.</details>

### Q2 [NAT] — Receptive Field of Three $3 \times 3$ Convs ($S=1$)
What is the receptive field size after $3$ stacked $3 \times 3$ conv layers with stride $1$?
<details><summary>Solution</summary>$r_0 = 1 \to r_1 = 3 \to r_2 = 5 \to r_3 = \mathbf{7}$ ($7 \times 7$).</details>
