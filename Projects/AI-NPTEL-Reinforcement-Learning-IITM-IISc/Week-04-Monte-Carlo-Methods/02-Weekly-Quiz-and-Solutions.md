# Week 04: NPTEL Quiz & Detailed Worked Solutions

> **Navigation:** [← Lecture Notes](./01-Lecture-Notes.md) | [Course Home](../README.md) | [PyTorch Lab](./week04_mc_pytorch.py)

---

### Q1 [NAT] — First-Visit vs. Every-Visit MC
An episode visits state $A$ twice: $A \xrightarrow{r=2} B \xrightarrow{r=4} A \xrightarrow{r=6} \text{Terminal}$ ($\gamma = 0.5$). Starting from $V(A) = 0$ with $\alpha = 0.5$, what is $V(A)$ after this episode under **First-Visit** vs. **Every-Visit** MC?

<details>
<summary>Reveal Detailed Solution</summary>

1. Compute returns at both visits to $A$:
   - 2nd visit ($t = 2$): $G_2 = 6.0$
   - 1st visit ($t = 0$): $G_0 = 2 + 0.5(4) + 0.5^2(6) = 2 + 2 + 1.5 = 5.5$
2. **First-Visit MC** (updates only on $t = 0$):

$$
V(A) \leftarrow 0 + 0.5(5.5 - 0) = \mathbf{2.75}
$$

3. **Every-Visit MC** (updates at $t = 2$, then $t = 0$):

$$
V(A) \leftarrow 0 + 0.5(6.0 - 0) = 3.0 \implies V(A) \leftarrow 3.0 + 0.5(5.5 - 3.0) = \mathbf{4.25}
$$

</details>

---

### Q2 [NAT] — Importance Sampling Ratio
A trajectory of 2 steps has $(s_0, a_0), (s_1, a_1)$ with $\pi(a_0\mid s_0) = 0.8, b(a_0\mid s_0) = 0.5$ and $\pi(a_1\mid s_1) = 0.9, b(a_1\mid s_1) = 0.3$. Compute $\rho_{0:1}$.

<details>
<summary>Reveal Detailed Solution</summary>

$$
\rho_{0:1} = \prod_{k=0}^1 \frac{\pi(a_k \mid s_k)}{b(a_k \mid s_k)} = \frac{0.8}{0.5} \times \frac{0.9}{0.3} = 1.6 \times 3.0 = \mathbf{4.8}
$$

</details>

---

### Q3 [MCQ] — Why Weighted Importance Sampling?
Why does Weighted Importance Sampling usually outperform Ordinary Importance Sampling in practice?
- A) Ordinary IS is biased, whereas Weighted IS is unbiased.
- B) Ordinary IS can suffer unbounded/infinite variance when $\rho$ is large across long trajectories, whereas Weighted IS keeps estimates within the convex hull of observed returns (bounded variance).
- C) Weighted IS does not require the coverage assumption.
- D) Weighted IS works without trajectories.

<details>
<summary>Reveal Detailed Solution</summary>

**Answer: B.** Ordinary IS is unbiased ($\mathbb{E}[\rho G] = V^\pi$) but can have infinite variance; Weighted IS introduces finite-sample bias (which vanishes as $N \to \infty$) in exchange for dramatically lower, bounded variance.

</details>

---

### Q4 [NAT] — $\epsilon$-Greedy Action Probability
In an $\epsilon$-soft policy with $\epsilon = 0.2$ and $|\mathcal{A}| = 4$ actions, what is the probability of choosing the greedy action $a^*$?

<details>
<summary>Reveal Detailed Solution</summary>

The greedy action is chosen both when exploiting ($1 - \epsilon$) and with probability $1/|\mathcal{A}|$ when exploring ($\epsilon$):

$$
\pi(a^* \mid s) = (1 - \epsilon) + \frac{\epsilon}{|\mathcal{A}|} = 0.80 + \frac{0.20}{4} = 0.80 + 0.05 = \mathbf{0.85}
$$

</details>
