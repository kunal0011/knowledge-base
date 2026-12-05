# Week 03: NPTEL Quiz & Detailed Worked Solutions

> **Navigation:** [← Lecture Notes](./01-Lecture-Notes.md) | [Course Home](../README.md) | [PyTorch Lab](./week03_dp_pytorch.py)

---

### Q1 [NAT] — Contraction Error Bound
If $\gamma = 0.9$ and $\|V_1 - V_0\|_\infty = 10.0$, what is the guaranteed upper bound on $\|V_3 - V_2\|_\infty$?

<details>
<summary>Reveal Detailed Solution</summary>

By repeated application of the $\gamma$-contraction property:

$$
\|V_3 - V_2\|_\infty = \|\mathcal{T}^* V_2 - \mathcal{T}^* V_1\|_\infty \le \gamma \|V_2 - V_1\|_\infty \le \gamma^2 \|V_1 - V_0\|_\infty
$$

Substituting $\gamma = 0.9$ and $\|V_1 - V_0\|_\infty = 10.0$:

$$
0.9^2 \times 10.0 = 0.81 \times 10.0 = \mathbf{8.1}
$$

</details>

---

### Q2 [NAT] — Value Iteration Step
Given $V_2 = [4.5, 2.0]$ from the Lecture Numerical ($\gamma = 0.5$), compute $V_3(s_1)$ and $V_3(s_2)$.

<details>
<summary>Reveal Detailed Solution</summary>

1. For $s_1$:

$$
V_3(s_1) = \max\big(2 + 0.5(4.5),\ 4 + 0.5(2.0)\big) = \max(4.25,\ 5.0) = \mathbf{5.0}
$$

2. For $s_2$:

$$
V_3(s_2) = \max\big(1 + 0.5(2.0),\ 0 + 0.5(4.5)\big) = \max(2.0,\ 2.25) = \mathbf{2.25}
$$

</details>

---

### Q3 [MCQ] — Policy Improvement Theorem
If $Q^\pi(s, \pi'(s)) \ge V^\pi(s)$ for all $s \in \mathcal{S}$, what does the Policy Improvement Theorem guarantee?
- A) $V^{\pi'}(s) \ge V^\pi(s)$ for all $s \in \mathcal{S}$.
- B) $V^{\pi'}(s) \ge V^\pi(s)$ only for the starting state $s_0$.
- C) $\pi'$ must already be $\pi^*$.
- D) The Bellman operator becomes linear.

<details>
<summary>Reveal Detailed Solution</summary>

**Answer: A.** Unrolling the one-step improvement $V^\pi(s) \le Q^\pi(s, \pi'(s)) = \mathbb{E}_{\pi'}[R_{t+1} + \gamma V^\pi(S_{t+1})]$ infinitely gives $V^\pi(s) \le V^{\pi'}(s)$ for **every** state $s \in \mathcal{S}$.

</details>

---

### Q4 [MSQ] — Uniqueness of Optimal Solutions
Which of the following statements are **TRUE** for any finite MDP with $\gamma \in [0, 1)$?
- A) The optimal state-value function $V^*$ is unique.
- B) The optimal action-value function $Q^*$ is unique.
- C) The optimal deterministic policy $\pi^*$ is always unique.
- D) $\mathcal{T}^*$ is a $\gamma$-contraction in $L_\infty$ norm.

<details>
<summary>Reveal Detailed Solution</summary>

**Answer: A, B, and D.** Both $V^*$ and $Q^*$ are unique fixed points of $\gamma$-contractions; however, if multiple actions tie for $\max_a Q^*(s, a)$, there can be multiple distinct optimal policies $\pi^*$.

</details>
