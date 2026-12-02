# Week 01: NPTEL Assignment / Quiz & Worked Solutions

> **Navigation:** [← Lecture Notes](./01-Lecture-Notes.md) | [Course Home](../README.md) | [PyTorch Lab](./week01_bandits_pytorch.py)
> **Passing Bar:** $\ge 7/10$ ($70\%$). Work every numerical by hand before expanding `<details>`!

---

### Question 1 (Conceptual — MCQ)
Which of the following best describes why **constant $\epsilon$-greedy** ($\epsilon = 0.1$) cannot achieve $O(\log T)$ asymptotic regret?
- A) It fails to update $Q_t(a)$ when $N_t(a)$ is large.
- B) It continues selecting suboptimal arms with probability $\frac{\epsilon}{K}$ at every step, incurring $\Omega(T)$ linear regret.
- C) Sample-average updates diverge when $\epsilon > 0$.
- D) It requires knowing the true reward variance $\sigma^2$.

<details>
<summary>Reveal Solution</summary>

**Answer: B.** With constant $\epsilon$, every suboptimal arm is sampled at least $\frac{\epsilon}{K} T$ times in expectation, yielding linear regret $L_T = \sum_{a: \Delta_a > 0} \Delta_a \mathbb{E}[N_T(a)] = \Omega(\epsilon T)$.

</details>

---

### Question 2 (Numerical — Incremental & Constant Step-Size)
An arm's initial estimate is $Q_1 = 4.0$. Over 3 pulls, it yields rewards $R_1 = 8.0, R_2 = 2.0, R_3 = 10.0$. Using constant step size $\alpha = 0.25$, compute $Q_4$ (rounded to 4 decimal places).

<details>
<summary>Reveal Solution</summary>

- $Q_2 = 4.0 + 0.25(8.0 - 4.0) = 4.0 + 1.0 = 5.0$
- $Q_3 = 5.0 + 0.25(2.0 - 5.0) = 5.0 - 0.75 = 4.25$
- $Q_4 = 4.25 + 0.25(10.0 - 4.25) = 4.25 + 0.25(5.75) = 4.25 + 1.4375 = \mathbf{5.6875}$

</details>

---

### Question 3 (Numerical — Weight Decay in Non-Stationary Bandits)
In Question 2 ($\alpha = 0.25$, 3 rewards $R_1, R_2, R_3$ with initial $Q_1$), what exact scalar weight is assigned to the initial estimate $Q_1$ and to the oldest reward $R_1$ in $Q_4$?

<details>
<summary>Reveal Solution</summary>

From $Q_{n+1} = (1 - \alpha)^n Q_1 + \sum_{i=1}^n \alpha (1 - \alpha)^{n - i} R_i$ with $n = 3, \alpha = 0.25$:
- Weight on $Q_1$: $(1 - 0.25)^3 = 0.75^3 = \mathbf{0.421875}$
- Weight on $R_1$ ($i = 1$): $0.25 \times (0.75)^{3 - 1} = 0.25 \times 0.5625 = \mathbf{0.140625}$
*(Sanity check: $0.421875 + 0.140625 + 0.1875 + 0.25 = 1.0000$)*

</details>

---

### Question 4 (Numerical — UCB1 Selection)
In a 2-armed bandit at $t = e^2 \approx 7.389$ (so $\ln t = 2$), with $c = 1$:
- Arm A: $Q_t(A) = 0.80$, $N_t(A) = 8$
- Arm B: $Q_t(B) = 0.50$, $N_t(B) = 2$

Which arm does UCB1 select, and what are both UCB scores?

<details>
<summary>Reveal Solution</summary>

Using $Q_t(a) + c\sqrt{\frac{\ln t}{N_t(a)}}$ with $c = 1, \ln t = 2$:
- $\text{UCB}(A) = 0.80 + \sqrt{2 / 8} = 0.80 + \sqrt{0.25} = 0.80 + 0.50 = \mathbf{1.30}$
- $\text{UCB}(B) = 0.50 + \sqrt{2 / 2} = 0.50 + 1.00 = \mathbf{1.50}$
UCB1 selects **Arm B** ($1.50 > 1.30$).

</details>

---

### Question 5 (Numerical — Regret Calculation)
A 3-armed bandit has true means $q_*(1) = 0.9, q_*(2) = 0.6, q_*(3) = 0.4$. Over $T = 100$ steps, a policy pulls Arm 1 $70$ times, Arm 2 $20$ times, and Arm 3 $10$ times. Compute the exact total regret $L_{100}$.

<details>
<summary>Reveal Solution</summary>

- Optimal mean $q^* = 0.9$.
- Gaps: $\Delta_1 = 0$, $\Delta_2 = 0.9 - 0.6 = 0.3$, $\Delta_3 = 0.9 - 0.4 = 0.5$.
- $L_{100} = 0(70) + 0.3(20) + 0.5(10) = 6.0 + 5.0 = \mathbf{11.0}$.

</details>

---

### Question 6 (Numerical — Thompson Sampling Beta Posterior)
An arm starts with $\text{Beta}(1, 1)$. After 10 pulls, it observes 7 rewards of $1$ and 3 rewards of $0$. What is the updated posterior distribution and its exact posterior mean?

<details>
<summary>Reveal Solution</summary>

- Posterior: $\text{Beta}(1 + 7,\ 1 + 3) = \mathbf{\text{Beta}(8, 4)}$.
- Posterior Mean: $\frac{8}{8 + 4} = \frac{8}{12} = \frac{2}{3} \approx \mathbf{0.6667}$.

</details>

---

### Question 7 (Numerical — Gradient Bandit)
A 3-armed Gradient Bandit has $H = [0, 0, 0]$, $\alpha = 0.2$, baseline $\bar{R} = 1.0$. It selects Arm 1 and observes $R = 4.0$. Compute $H_{\text{new}}(1)$ and $H_{\text{new}}(2)$.

<details>
<summary>Reveal Solution</summary>

- $\pi(1) = \pi(2) = \pi(3) = 1/3$.
- $R - \bar{R} = 4.0 - 1.0 = 3.0$.
- $H_{\text{new}}(1) = 0 + 0.2(3.0)(1 - 1/3) = 0.6 \times \frac{2}{3} = \mathbf{0.40}$.
- $H_{\text{new}}(2) = 0 - 0.2(3.0)(1/3) = -0.6 \times \frac{1}{3} = \mathbf{-0.20}$.

</details>

---

### Question 8 (Conceptual — MSQ)
Which statements are **TRUE** about Optimistic Initial Values ($Q_1(a) = 5$ when true rewards $\sim \mathcal{N}(0, 1)$)?
- A) It encourages early exploration even when $\epsilon = 0$.
- B) It is well-suited for non-stationary problems where reward distributions shift at $t = 5000$.
- C) Every time an arm is pulled, its actual reward is likely lower than $5$, causing "disappointment" and prompting the agent to try other arms.
- D) It requires storing all past rewards in memory.

<details>
<summary>Reveal Solution</summary>

**Answer: A and C.** Optimistic initialization only drives exploration at the start; once all arms have been pulled a few times, it cannot adapt to shifts at $t = 5000$ (so B is false), and it uses $O(1)$ incremental updates (D is false).

</details>

---

### Question 9 (Numerical — Lai–Robbins Lower Bound)
For a 2-armed Bernoulli bandit with $p_1 = 0.8$ (optimal) and $p_2 = 0.5$, compute $D_{\text{KL}}(p_2 \parallel p_1)$ in nats (use $\ln$) and the asymptotic coefficient $\frac{\Delta_2}{D_{\text{KL}}(p_2 \parallel p_1)}$ multiplying $\ln T$ in the Lai–Robbins bound.

<details>
<summary>Reveal Solution</summary>

- $\Delta_2 = 0.8 - 0.5 = 0.3$.
- $D_{\text{KL}}(\text{Bern}(0.5) \parallel \text{Bern}(0.8)) = 0.5 \ln\frac{0.5}{0.8} + 0.5 \ln\frac{0.5}{0.2} = 0.5(-0.4700) + 0.5(0.9163) = \mathbf{0.2231\text{ nats}}$.
- Lai–Robbins coefficient: $\frac{0.3}{0.2231} \approx \mathbf{1.344}$.

</details>

---

### Question 10 (Conceptual — MCQ)
Why is a **baseline** $\bar{R}_t$ subtracted from $R_t$ in Gradient Bandits?
- A) To ensure $\sum_a \pi_t(a) = 1$.
- B) To reduce the variance of the preference gradient without changing its expected direction (unbiased variance reduction).
- C) To guarantee $Q_t(a) \ge 0$.
- D) To make the bandit problem Markovian.

<details>
<summary>Reveal Solution</summary>

**Answer: B.** Subtracting any action-independent baseline $\bar{R}_t$ has zero expected effect on the gradient ($\sum_a \bar{R}_t \nabla_H \pi_t(a) = \bar{R}_t \nabla_H (1) = 0$) while dramatically reducing variance.

</details>
