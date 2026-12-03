# Week 08: NPTEL Quiz & Detailed Worked Solutions

> **Navigation:** [← Lecture Notes](./01-Lecture-Notes.md) | [Course Home](../README.md) | [PyTorch Lab](./week08_dqn_pytorch.py)

---

### Q1 [NAT] — Dueling DQN Aggregation
If $V(s) = 5.0$ and raw advantage head outputs $A(s, \cdot) = [6.0, 2.0, 1.0]$, compute $Q(s, a_0)$ and $Q(s, a_2)$ using mean-centered Dueling aggregation.

<details>
<summary>Reveal Detailed Solution</summary>

1. Compute mean advantage: $\bar{A} = \frac{6.0 + 2.0 + 1.0}{3} = 3.0$.
2. Apply $Q(s, a) = V(s) + (A(s, a) - \bar{A})$:
   - $Q(s, a_0) = 5.0 + (6.0 - 3.0) = \mathbf{8.0}$
   - $Q(s, a_2) = 5.0 + (1.0 - 3.0) = \mathbf{3.0}$

</details>

---

### Q2 [NAT] — PER Sampling Probability & IS Weight
In a buffer of $N = 3$ transitions with priorities $p = [4, 1, 1]$ and $\alpha = 1.0$, compute the sampling probability $P(0)$ and unnormalized IS weight $w_0 = (N \cdot P(0))^{-\beta}$ for $\beta = 0.5$.

<details>
<summary>Reveal Detailed Solution</summary>

1. Sampling probability:

$$
P(0) = \frac{4^1}{4^1 + 1^1 + 1^1} = \frac{4}{6} = \mathbf{\frac{2}{3} \approx 0.6667}
$$

2. Importance Sampling weight:

$$
w_0 = \left(3 \times \frac{2}{3}\right)^{-0.5} = 2^{-0.5} = \frac{1}{\sqrt{2}} \approx \mathbf{0.7071}
$$

</details>

---

### Q3 [MCQ] — Why Huber Loss Instead of MSE in DQN?
Why does DQN use Huber (Smooth $L_1$) loss instead of standard MSE on TD errors?
- A) Huber loss behaves quadratically for small errors ($|\delta| \le 1$) and linearly for large errors ($|\delta| > 1$), preventing outlier TD spikes from causing exploding gradients.
- B) Huber loss eliminates the need for a replay buffer.
- C) MSE is non-differentiable at 0.
- D) Huber loss guarantees zero overestimation bias.

<details>
<summary>Reveal Detailed Solution</summary>

**Answer: A.** Linear growth for large $|\delta|$ bounds the gradient magnitude to $\pm 1$, stabilizing training early on when targets are noisy.

</details>
