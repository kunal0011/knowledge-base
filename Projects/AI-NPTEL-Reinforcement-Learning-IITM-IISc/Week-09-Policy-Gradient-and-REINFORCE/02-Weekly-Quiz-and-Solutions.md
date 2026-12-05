# Week 09: NPTEL Quiz & Detailed Worked Solutions

> **Navigation:** [← Lecture Notes](./01-Lecture-Notes.md) | [Course Home](../README.md) | [PyTorch Lab](./week09_reinforce_pytorch.py)

---

### Q1 [NAT] — Softmax Policy Gradient
A 2-action softmax policy has logits $\theta = [0, 0]$ so $\pi(a_0) = \pi(a_1) = 0.5$. Action $a_0$ is chosen with $G_t - b = +6.0$. Compute $\nabla_\theta \log \pi_\theta(a_0)$ and the gradient ascent step with $\alpha = 0.1$.

<details>
<summary>Reveal Detailed Solution</summary>

1. Derivative of log-softmax for chosen index $k = 0$:

$$
\nabla_\theta \log \pi_\theta(a_0) = \mathbf{e}_0 - \pi_\theta = \begin{bmatrix} 1 - 0.5 \\ 0 - 0.5 \end{bmatrix} = \mathbf{\begin{bmatrix} 0.5 \\ -0.5 \end{bmatrix}}
$$

2. Gradient ascent update $\theta_{\text{new}} = \theta + \alpha (G_t - b)\nabla_\theta \log \pi_\theta(a_0)$:

$$
\Delta \theta = 0.1(6.0)\begin{bmatrix} 0.5 \\ -0.5 \end{bmatrix} = \mathbf{\begin{bmatrix} 0.3 \\ -0.3 \end{bmatrix}}
$$

</details>

---

### Q2 [MCQ] — Why Reward-to-Go $G_t$ Instead of Full Trajectory Return $R(\tau)$?
- A) Past rewards $r_1, \dots, r_t$ do not depend on $A_t$, so removing them preserves the exact expected gradient while reducing variance.
- B) Full trajectory return $R(\tau)$ is biased.
- C) Reward-to-go eliminates the need for $\log \pi_\theta$.
- D) Reward-to-go turns off-policy into on-policy.

<details>
<summary>Reveal Detailed Solution</summary>

**Answer: A.** Because $\mathbb{E}[r_k \nabla_\theta \log \pi_\theta(a_t \mid s_t)] = 0$ for all $k \le t$, dropping past rewards removes pure noise without introducing any bias.

</details>
