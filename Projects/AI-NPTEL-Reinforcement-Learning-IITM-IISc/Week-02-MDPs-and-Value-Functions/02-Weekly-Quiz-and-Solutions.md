# Week 02: NPTEL Quiz & Detailed Worked Solutions

> **Navigation:** [← Lecture Notes](./01-Lecture-Notes.md) | [Course Home](../README.md) | [PyTorch Lab](./week02_mdp_bellman_pytorch.py)
> **Instructions:** Attempt all 6 questions on paper before expanding the solutions.

---

### Q1 [NAT] — Discounted Return Recursion
An episode produces rewards $R_1 = -1, R_2 = 2, R_3 = 6, R_4 = 10$ with $\gamma = 0.5$. Compute $G_0$ and $G_2$.

<details>
<summary>Reveal Detailed Solution</summary>

Using the backward recursion $G_t = R_{t+1} + \gamma G_{t+1}$ with $G_4 = 0$:
1. $G_3 = R_4 + 0.5(0) = 10.0$
2. $G_2 = R_3 + 0.5 G_3 = 6 + 0.5(10) = \mathbf{11.0}$
3. $G_1 = R_2 + 0.5 G_2 = 2 + 0.5(11.0) = 7.5$
4. $G_0 = R_1 + 0.5 G_1 = -1 + 0.5(7.5) = \mathbf{2.75}$

</details>

---

### Q2 [NAT] — Matrix Bellman Expectation
Given $\gamma = 0.8$, $\mathbf{r}^\pi = [1, 0]^T$, $\mathbf{P}^\pi = \begin{bmatrix} 0.5 & 0.5 \\ 0 & 1 \end{bmatrix}$, find $V^\pi(s_1)$ and $V^\pi(s_2)$.

<details>
<summary>Reveal Detailed Solution</summary>

Write out $\mathbf{v}^\pi = \mathbf{r}^\pi + \gamma \mathbf{P}^\pi \mathbf{v}^\pi$ component-by-component:
1. Row 2 ($s_2$ is an absorbing state with 0 reward):

$$
V^\pi(s_2) = 0 + 0.8 \big(0 \cdot V^\pi(s_1) + 1 \cdot V^\pi(s_2)\big) = 0.8 V^\pi(s_2) \implies 0.2 V^\pi(s_2) = 0 \implies V^\pi(s_2) = \mathbf{0}
$$

2. Row 1:

$$
V^\pi(s_1) = 1 + 0.8 \big(0.5 V^\pi(s_1) + 0.5(0)\big) = 1 + 0.4 V^\pi(s_1)
$$

$$
0.6 V^\pi(s_1) = 1 \implies V^\pi(s_1) = \frac{1}{0.6} = \mathbf{\frac{5}{3} \approx 1.6667}
$$

</details>

---

### Q3 [MCQ] — Invertibility of $(\mathbf{I} - \gamma \mathbf{P}^\pi)$
Why is $\mathbf{I} - \gamma \mathbf{P}^\pi$ guaranteed invertible for any $\gamma \in [0, 1)$?
- A) $\mathbf{P}^\pi$ is always symmetric.
- B) All eigenvalues of $\mathbf{P}^\pi$ satisfy $|\lambda_i| \le 1$, so $|\gamma \lambda_i| < 1$ and $1$ cannot be an eigenvalue of $\gamma \mathbf{P}^\pi$.
- C) $\mathbf{P}^\pi$ has all positive entries.
- D) $\gamma$ is strictly positive.

<details>
<summary>Reveal Detailed Solution</summary>

**Answer: B.** Since $\mathbf{P}^\pi$ is row-stochastic ($\|\mathbf{P}^\pi\|_\infty = 1$), its spectral radius is $\rho(\mathbf{P}^\pi) = 1$. Thus $\rho(\gamma \mathbf{P}^\pi) = \gamma < 1$, meaning $\mathbf{I} - \gamma \mathbf{P}^\pi$ has no zero eigenvalues and is strictly invertible (and its Neumann series $\sum_{k=0}^\infty (\gamma \mathbf{P}^\pi)^k$ converges!).

</details>

---

### Q4 [NAT] — $V^\pi(s)$ from $Q^\pi(s, a)$
In state $s$, $\pi(a_1 \mid s) = 0.3, \pi(a_2 \mid s) = 0.7$, $Q^\pi(s, a_1) = 10$, $Q^\pi(s, a_2) = -2$. Compute $V^\pi(s)$.

<details>
<summary>Reveal Detailed Solution</summary>

$$
V^\pi(s) = \sum_a \pi(a \mid s) Q^\pi(s, a) = 0.3(10) + 0.7(-2) = 3.0 - 1.4 = \mathbf{1.6}
$$

</details>

---

### Q5 [MSQ] — Reward Shaping in Episodic vs. Continuing MDPs
Suppose we add a constant $c = +1$ to every reward $R_t' = R_t + 1$. Which statements are **TRUE**?
- A) In a continuing task with $\gamma < 1$, all state values shift by $+\frac{1}{1-\gamma}$ and optimal policies stay identical.
- B) In an episodic task, adding $+1$ per step encourages the agent to survive longer (delay termination).
- C) Potential-based shaping $F(s, a, s') = \gamma \Phi(s') - \Phi(s)$ always preserves optimal policies.
- D) Adding $+1$ never changes optimal policies in any MDP.

<details>
<summary>Reveal Detailed Solution</summary>

**Answer: A, B, and C.** In an episodic task of length $T$, total return increases by $\sum_{t=0}^{T-1} \gamma^t$, which depends on episode length $T$—so $+1$ incentivizes delaying termination (e.g., an agent refusing to exit a maze!). Potential-based shaping (Ng et al., 1999) telescopes to $-\Phi(S_0)$ and preserves $\pi^*$.

</details>

---

### Q6 [MCQ] — Matrix Inversion vs. Iterative DP Complexity
For an MDP with $|\mathcal{S}| = 10{,}000$ states, why do we avoid solving $\mathbf{v}^\pi = (\mathbf{I} - \gamma \mathbf{P}^\pi)^{-1}\mathbf{r}^\pi$ directly?
- A) Direct matrix inversion takes $O(|\mathcal{S}|^3) = 10^{12}$ FLOPs and $O(|\mathcal{S}|^2)$ memory, whereas iterative sweeps exploit sparsity and take $O(|\mathcal{S}|^2)$ (or $O(|\text{edges}|)$) per sweep.
- B) $(\mathbf{I} - \gamma \mathbf{P}^\pi)$ is not invertible for $\gamma = 0.9$.
- C) Matrix inversion only works for deterministic policies.
- D) Iterative DP gives exact answers in 1 step.

<details>
<summary>Reveal Detailed Solution</summary>

**Answer: A.** At $|\mathcal{S}| = 10^4$, $|\mathcal{S}|^3 = 10^{12}$ operations is prohibitive, while iterative Bellman evaluation converges rapidly at rate $\gamma^k$.

</details>
