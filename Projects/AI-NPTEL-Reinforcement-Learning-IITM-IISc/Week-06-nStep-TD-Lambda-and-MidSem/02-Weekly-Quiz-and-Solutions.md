# Week 06: Weekly Quiz & Mid-Semester Exam (Weeks 1–6)

> **Navigation:** [← Lecture Notes](./01-Lecture-Notes.md) | [Course Home](../README.md) | [PyTorch Lab](./week06_td_lambda_pytorch.py)
> **Passing Bar:** $\ge 70\%$ across all 6 Mid-Sem problems.

---

### Mid-Sem Problem 1 [NAT] — Bandits: UCB1 & Regret (Week 1)
In a 2-armed bandit at $t = e^4 \approx 54.6$ ($\ln t = 4$) with $c = 1$, Arm 1 has $Q(1) = 0.9, N(1) = 16$ and Arm 2 has $Q(2) = 0.6, N(2) = 4$. Which arm is chosen by UCB1, and what is $\text{UCB}(2) - \text{UCB}(1)$?

<details>
<summary>Reveal Detailed Solution</summary>

Using $\text{UCB}(a) = Q(a) + c\sqrt{\frac{\ln t}{N(a)}}$ with $c = 1, \ln t = 4$:
- $\text{UCB}(1) = 0.9 + \sqrt{4 / 16} = 0.9 + 0.5 = \mathbf{1.40}$
- $\text{UCB}(2) = 0.6 + \sqrt{4 / 4} = 0.6 + 1.0 = \mathbf{1.60}$
UCB1 selects **Arm 2**, and $\text{UCB}(2) - \text{UCB}(1) = 1.60 - 1.40 = \mathbf{0.20}$.

</details>

---

### Mid-Sem Problem 2 [NAT] — MDP Matrix Bellman (Week 2)
Given $\gamma = 0.5$, $\mathbf{r}^\pi = [4, 2]^T$, $\mathbf{P}^\pi = \begin{bmatrix} 0 & 1 \\ 1 & 0 \end{bmatrix}$, compute $V^\pi(s_1)$ and $V^\pi(s_2)$.

<details>
<summary>Reveal Detailed Solution</summary>

From $\mathbf{v}^\pi = \mathbf{r}^\pi + \gamma \mathbf{P}^\pi \mathbf{v}^\pi$:
1. $V_1 = 4 + 0.5 V_2$
2. $V_2 = 2 + 0.5 V_1$
Substitute (2) into (1):

$$
V_1 = 4 + 0.5(2 + 0.5 V_1) = 5 + 0.25 V_1 \implies 0.75 V_1 = 5 \implies V_1 = \mathbf{\frac{20}{3} \approx 6.6667}
$$

$$
V_2 = 2 + 0.5\left(\frac{20}{3}\right) = 2 + \frac{10}{3} = \mathbf{\frac{16}{3} \approx 5.3333}
$$

</details>

---

### Mid-Sem Problem 3 [NAT] — Banach Contraction Error Bound (Week 3)
If $\|V_1 - V_0\|_\infty = 8$ and $\gamma = 0.5$, what is the guaranteed upper bound on $\|V_4 - V^*\|_\infty$?

<details>
<summary>Reveal Detailed Solution</summary>

1. By $\gamma$-contraction, $\|V_5 - V_4\|_\infty \le \gamma^4 \|V_1 - V_0\|_\infty = 0.5^4(8) = \frac{8}{16} = 0.5$.
2. By the Banach a posteriori bound:

$$
\|V_4 - V^*\|_\infty \le \frac{\|V_5 - V_4\|_\infty}{1 - \gamma} = \frac{0.5}{1 - 0.5} = \mathbf{1.0}
$$

</details>

---

### Mid-Sem Problem 4 [NAT] — Ordinary vs. Weighted Importance Sampling (Week 4)
Two episodes yield $(\rho_1 = 3.0, G_1 = 2.0)$ and $(\rho_2 = 1.0, G_2 = 6.0)$. Compute Ordinary IS and Weighted IS estimates.

<details>
<summary>Reveal Detailed Solution</summary>

- **Ordinary IS:** $\frac{3.0(2.0) + 1.0(6.0)}{2} = \frac{12.0}{2} = \mathbf{6.0}$
- **Weighted IS:** $\frac{3.0(2.0) + 1.0(6.0)}{3.0 + 1.0} = \frac{12.0}{4.0} = \mathbf{3.0}$

</details>

---

### Mid-Sem Problem 5 [NAT] — Q-Learning vs. SARSA (Week 5)
At $s_1 \xrightarrow{a_1, r=3} s_2$, $Q(s_1, a_1) = 5$, $Q(s_2, a_1) = 10, Q(s_2, a_2) = 2$. With $\alpha = 0.5, \gamma = 0.8$ and $A_{t+1} = a_2$, compute Q-Learning vs. SARSA updates.

<details>
<summary>Reveal Detailed Solution</summary>

- **Q-Learning** (uses $\max_{a'} Q(s_2, a') = 10$):

$$
5 + 0.5\big(3 + 0.8(10) - 5\big) = 5 + 0.5(6) = \mathbf{8.0}
$$

- **SARSA** (uses actual $A_{t+1} = a_2 \implies Q(s_2, a_2) = 2$):

$$
5 + 0.5\big(3 + 0.8(2) - 5\big) = 5 + 0.5(-0.4) = \mathbf{4.8}
$$

</details>

---

### Mid-Sem Problem 6 [NAT] — Eligibility Traces (Week 6)
A 3-step episode visits $s_0 \to s_1 \to s_0 \to \text{Term}$. With $\gamma = 0.8, \lambda = 0.5$, compute the accumulating trace $E_2(s_0)$ at $t = 2$ (assuming $E_{-1} = 0$).

<details>
<summary>Reveal Detailed Solution</summary>

Here $\gamma\lambda = 0.8 \times 0.5 = 0.4$:
- $t = 0$ ($S_0 = s_0$): $E_0(s_0) = 0.4(0) + 1 = 1.0$
- $t = 1$ ($S_1 = s_1$): $E_1(s_0) = 0.4(1.0) + 0 = 0.4$
- $t = 2$ ($S_2 = s_0$): $E_2(s_0) = 0.4(0.4) + 1 = \mathbf{1.16}$

</details>
