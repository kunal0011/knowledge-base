# Week 07: NPTEL Quiz & Detailed Worked Solutions

> **Navigation:** [← Lecture Notes](./01-Lecture-Notes.md) | [Course Home](../README.md) | [PyTorch Lab](./week07_linear_fa_pytorch.py)

---

### Q1 [NAT] — Linear Semi-Gradient TD(0)
Given $\mathbf{w} = [2, -1]^T$, $\mathbf{x}(s_1) = [1, 1]^T, \mathbf{x}(s_2) = [0, 2]^T$, $r = 4, \gamma = 0.5, \alpha = 0.2$. Compute $\mathbf{w}_{\text{new}}$.

<details>
<summary>Reveal Detailed Solution</summary>

1. $\hat{v}(s_1) = 2(1) + (-1)(1) = 1.0$, $\hat{v}(s_2) = 2(0) + (-1)(2) = -2.0$.
2. $\delta = 4.0 + 0.5(-2.0) - 1.0 = 3.0 - 1.0 = \mathbf{2.0}$.
3. $\mathbf{w}_{\text{new}} = [2, -1]^T + 0.2(2.0)[1, 1]^T = [2 + 0.4, -1 + 0.4]^T = \mathbf{[2.4, -0.6]^T}$.

</details>

---

### Q2 [MCQ] — The Deadly Triad
Which 3 ingredients form the Deadly Triad, and why does removing **off-policy** (going on-policy) restore stability for Linear TD(0)?
- A) Function Approximation, Bootstrapping, Off-Policy training; on-policy sampling matches the stationary distribution $\mu$ of $\mathbf{P}^\pi$, making $\mathbf{A} = \mathbf{X}^T \mathbf{D}(\mathbf{I} - \gamma \mathbf{P}^\pi)\mathbf{X}$ positive-definite.
- B) Replay Buffer, Target Net, $\epsilon$-greedy.
- C) Discount $\gamma$, Learning rate $\alpha$, Batch size.
- D) Tabular representation, Monte Carlo, On-Policy.

<details>
<summary>Reveal Detailed Solution</summary>

**Answer: A.** On-policy stationary distribution $\mu$ guarantees $\mathbf{D}(\mathbf{I} - \gamma \mathbf{P}^\pi)$ is positive-definite, so semi-gradient TD(0) converges to the unique TD fixed point $\mathbf{w}_{\text{TD}}$.

</details>

---

### Q3 [NAT] — Tsitsiklis–Van Roy Error Bound
If the best linear approximation error is $\min_{\mathbf{w}} \sqrt{\overline{\text{VE}}(\mathbf{w})} = 2.0$ and $\gamma = 0.6$, compute the worst-case TD fixed-point RMSE bound $\frac{2.0}{\sqrt{1 - \gamma^2}}$.

<details>
<summary>Reveal Detailed Solution</summary>

$$
\sqrt{1 - 0.6^2} = \sqrt{0.64} = 0.8 \implies \frac{2.0}{0.8} = \mathbf{2.5}
$$

</details>
