# Week 05: NPTEL Quiz & Detailed Worked Solutions

> **Navigation:** [← Lecture Notes](./01-Lecture-Notes.md) | [Course Home](../README.md) | [PyTorch Lab](./week05_td_control_pytorch.py)

---

### Q1 [NAT] — TD(0) Update
Given $V(s_1) = 3.0, V(s_2) = 8.0$, transition $s_1 \xrightarrow{r = 2.0} s_2$, $\gamma = 0.5, \alpha = 0.4$. Compute the TD error $\delta_0$ and updated $V(s_1)$.

<details>
<summary>Reveal Detailed Solution</summary>

1. TD Error: $\delta_0 = R_1 + \gamma V(s_2) - V(s_1) = 2.0 + 0.5(8.0) - 3.0 = 6.0 - 3.0 = \mathbf{3.0}$.
2. Update: $V(s_1) \leftarrow 3.0 + 0.4(3.0) = 3.0 + 1.2 = \mathbf{4.2}$.

</details>

---

### Q2 [NAT] — Expected SARSA
In $s_2$, $\pi(a_1\mid s_2) = 0.9, \pi(a_2\mid s_2) = 0.1$, $Q(s_2, a_1) = 12, Q(s_2, a_2) = 4$. With $R = 5, \gamma = 0.9, \alpha = 0.2, Q(s_1, a_1) = 10$, compute Expected SARSA's updated $Q(s_1, a_1)$.

<details>
<summary>Reveal Detailed Solution</summary>

1. Expected next Q-value: $\sum_{a'} \pi(a'\mid s_2) Q(s_2, a') = 0.9(12) + 0.1(4) = 10.8 + 0.4 = 11.2$.
2. TD Target: $5 + 0.9(11.2) = 5 + 10.08 = 15.08$.
3. Update: $10 + 0.2(15.08 - 10) = 10 + 0.2(5.08) = \mathbf{11.016}$.

</details>

---

### Q3 [MCQ] — Maximization Bias & Double Q-Learning
How does Double Q-Learning eliminate Maximization Bias?
- A) By setting $\gamma = 0$.
- B) By using one estimator ($Q_1$) to **select** the greedy action $a^* = \arg\max_a Q_1(s', a)$ and an independent estimator ($Q_2$) to **evaluate** it ($Q_2(s', a^*)$).
- C) By removing $\epsilon$-greedy exploration.
- D) By averaging over all past episodes.

<details>
<summary>Reveal Detailed Solution</summary>

**Answer: B.** Since $Q_2$'s noise is independent of $Q_1$'s $\arg\max$ selection, $\mathbb{E}[Q_2(s', \arg\max_a Q_1(s', a))] = Q(s', a^*)$ without upward Jensen bias.

</details>
