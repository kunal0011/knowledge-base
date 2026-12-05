# Week 11: Weekly Quiz & Detailed Solutions

> **Topic:** DDPG, TD3, SAC, MCTS, AlphaZero  
> **Instructions:** Solve all 6 questions carefully before expanding the solutions.

---

### Question 1
Which three mechanisms distinguish **TD3** (Twin Delayed DDPG) from **DDPG**?
- (A) Experience replay, target networks, and entropy regularization
- (B) Clipped double Q-learning, delayed policy updates, and target policy smoothing
- (C) Advantage normalization, PPO clipping, and GAE
- (D) Distributional C51 heads, noisy nets, and dueling architecture

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Fujimoto et al. (2018) designed TD3 specifically to fix function-approximation overestimation bias and high-variance actor updates in DDPG using:
1. **Clipped Double Q-Learning:** Using $\min_{i=1,2} Q_{\phi_i'}(s', \tilde{a}')$ for the Bellman target.
2. **Delayed Policy Updates:** Updating the actor and target networks every $d=2$ critic updates.
3. **Target Policy Smoothing:** Adding clipped Gaussian noise $\text{clip}(\epsilon, -c, c)$ to the target action $\mu_{\theta'}(s')$ to smooth out sharp Q-value peaks.

</details>

---

### Question 2
In Soft Actor-Critic (SAC), why must we subtract $\sum_i \log(1 - \tanh^2(u_i))$ when computing $\log \pi_\theta(a \mid s)$ for a squashed Gaussian action $a = \tanh(u)$?
- (A) To penalize large actions near $\pm 1$ as a regularizer
- (B) Because the change-of-variables formula for probability densities requires dividing by $|\det(\frac{da}{du})|$
- (C) To convert natural logarithms to base-2 entropy
- (D) Because $\tanh(u)$ is non-differentiable at $u = 0$

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
If $u \sim p_U(u)$ and $a = f(u)$ is an invertible smooth transformation, probability mass conservation $p_A(a)\, da = p_U(u)\, du$ gives:

$$
p_A(a) = p_U(u) \left|\det \frac{df(u)}{du}\right|^{-1}
$$

Taking logs: $\log p_A(a) = \log p_U(u) - \log \left|\det \frac{df(u)}{du}\right|$. Since $f(u)_i = \tanh(u_i)$ is elementwise, its Jacobian is diagonal with entries $\frac{d\tanh(u_i)}{du_i} = 1 - \tanh^2(u_i)$, yielding $-\sum_i \log(1 - \tanh^2(u_i))$.

</details>

---

### Question 3 (Numerical)
In TD3, the two target critics evaluate $(s', \tilde{a}')$ as $Q_{\phi_1'}(s', \tilde{a}') = 14.2$ and $Q_{\phi_2'}(s', \tilde{a}') = 12.8$. If $r = 1.5$, $\gamma = 0.99$, and the transition is non-terminal, what is the TD3 Bellman target $y$? *(Round to 2 decimal places.)*

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`14.17`**

**Step-by-Step Explanation:**
TD3 uses the minimum of the two target critics to prevent overestimation bias:

$$
y = r + \gamma \min\big(Q_{\phi_1'}(s', \tilde{a}'),\, Q_{\phi_2'}(s', \tilde{a}')\big) = 1.5 + 0.99 \times \min(14.2, 12.8) = 1.5 + 0.99(12.8) = 1.5 + 12.672 = 14.172 \approx 14.17
$$

</details>

---

### Question 4 (Numerical)
In SAC, suppose $r = 2.0$, $\gamma = 0.95$, $\alpha = 0.2$, $\min_{i=1,2} Q_{\phi_i'}(s', \tilde{a}') = 10.0$, and $\log \pi_\theta(\tilde{a}' \mid s') = -1.5$. Compute the soft Bellman target $y$.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`11.785`**

**Step-by-Step Explanation:**
The SAC soft Bellman target adds the entropy bonus $-\alpha \log \pi_\theta(\tilde{a}' \mid s')$:

$$
y = r + \gamma \Big(\min_{i=1,2} Q_{\phi_i'}(s', \tilde{a}') - \alpha \log \pi_\theta(\tilde{a}' \mid s')\Big)
$$

Substituting the numbers:

$$
y = 2.0 + 0.95 \Big(10.0 - 0.2 \times (-1.5)\Big) = 2.0 + 0.95(10.0 + 0.3) = 2.0 + 0.95(10.3) = 2.0 + 9.785 = 11.785
$$

Note how negative log-probability ($\log \pi = -1.5$) yields a *positive* entropy bonus $+0.3$, encouraging policies that retain uncertainty when optimal.

</details>

---

### Question 5 (Numerical)
In AlphaZero's PUCT formula $Q(s, a) + c_{\text{puct}} P(s, a) \frac{\sqrt{\sum_b N(s, b)}}{1 + N(s, a)}$, suppose $\sum_b N(s, b) = 16$, $c_{\text{puct}} = 2.0$, and action $a$ has $Q(s, a) = 0.5$, $P(s, a) = 0.25$, and $N(s, a) = 3$. What is the PUCT score for action $a$?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`1.0`**

**Step-by-Step Explanation:**
1. Compute the exploration term $U(s, a)$:

$$
U(s, a) = c_{\text{puct}} \cdot P(s, a) \cdot \frac{\sqrt{\sum_b N(s, b)}}{1 + N(s, a)} = 2.0 \times 0.25 \times \frac{\sqrt{16}}{1 + 3} = 0.5 \times \frac{4}{4} = 0.5
$$

2. Add the exploitation term $Q(s, a)$:

$$
\text{Score}(s, a) = Q(s, a) + U(s, a) = 0.5 + 0.5 = 1.0
$$

</details>

---

### Question 6
In AlphaZero, how does the search tree evaluate a newly expanded leaf node $s_L$ during MCTS?
- (A) By running 100 random Monte Carlo rollouts from $s_L$ to terminal states
- (B) By querying a single neural network $f_\theta(s_L) = (p, v)$ to obtain the prior probabilities $p$ and scalar value estimate $v$
- (C) By calling minimax with alpha-beta pruning to depth 10
- (D) By assigning $v = 0$ to all leaf nodes until a terminal state is reached

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Classic MCTS (e.g., for early Go engines) relied on fast random playouts (rollouts) from the leaf node to estimate its value, which had high variance and missed tactical nuances. AlphaZero replaced rollouts entirely with a single forward pass of its dual-headed ResNet $f_\theta(s_L) = (P(s_L, \cdot), v_\theta(s_L))$, which immediately provides both the action priors $P$ for child edges and the leaf value $v$ to back up.

</details>
