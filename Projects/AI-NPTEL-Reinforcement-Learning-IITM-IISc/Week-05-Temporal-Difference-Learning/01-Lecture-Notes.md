# Week 05: Temporal-Difference Learning (TD(0), SARSA, Q-Learning & Double Q)

> **Navigation:** [← Week 04](../Week-04-Monte-Carlo-Methods/01-Lecture-Notes.md) | [Course Home](../README.md) | [Week 05 Quiz & Solutions](./02-Weekly-Quiz-and-Solutions.md) | [PyTorch Lab](./week05_td_control_pytorch.py)

---

## 1. Intuition & Motivation: The Best of DP and MC

Monte Carlo (Week 4) learns from experience without a model, **but** must wait until an episode ends—impossible in continuing tasks (e.g., trading, autonomous driving) and slow when episodes last 10,000 steps. Dynamic Programming (Week 3) updates after 1 step via bootstrapping, **but** needs the full model $\mathcal{P}$.
**Temporal-Difference (TD) Learning** (Sutton, 1988) combines both: it **learns directly from raw experience** (model-free like MC) *and* **bootstraps after 1 step** (online like DP)!

---

## 2. Key Idea & Comparison (MC vs. TD vs. DP)

| Method | Model-Free? | Bootstraps? | Online (Step-by-Step)? | Target |
|:---|:---:|:---:|:---:|:---|
| **Dynamic Programming** | No | Yes | No (needs full sweep) | $\mathbb{E}_\pi[R_{t+1} + \gamma V(S_{t+1})]$ |
| **Monte Carlo** | Yes | No | No (waits for $S_T$) | $G_t$ |
| **TD(0)** | **Yes** | **Yes** | **Yes** | $R_{t+1} + \gamma V(S_{t+1})$ |

---

## 3. Rigorous Mathematical Formulation & Control Algorithms

### 3.1 TD(0) Prediction & The TD Error $\delta_t$

$$
V(S_t) \leftarrow V(S_t) + \alpha \underbrace{\Big(R_{t+1} + \gamma V(S_{t+1}) - V(S_t)\Big)}_{\text{TD Error } \delta_t}
$$

*(Note: In neurobiology, Schultz et al. (1997) famously showed that **dopamine neurons** in the mammalian midbrain encode this exact reward prediction error $\delta_t$!)*

### 3.2 On-Policy vs. Off-Policy TD Control
1. **SARSA (On-Policy — State-Action-Reward-State-Action):**
   Evaluates and improves the *same* $\epsilon$-greedy policy $\pi$ that generates data:

$$
Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha \Big[R_{t+1} + \gamma Q(S_{t+1}, A_{t+1}) - Q(S_t, A_t)\Big]
$$

2. **Q-Learning (Off-Policy — Watkins, 1989):**
   Directly learns $Q^*$ using the greedy $\max_{a'}$ target, regardless of exploratory behavior $b$:

$$
Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha \Big[R_{t+1} + \gamma \max_{a' \in \mathcal{A}} Q(S_{t+1}, a') - Q(S_t, A_t)\Big]
$$

   - **Cliff Walking Insight:** When exploring with $\epsilon = 0.1$, **Q-Learning** learns the optimal path right along the cliff edge (and occasionally falls off during training!), whereas **SARSA** accounts for its own $\epsilon$-exploratory slips and learns the safer inland path—achieving higher *online* return!
3. **Expected SARSA:**
   Replaces the single sampled $A_{t+1}$ with the exact expectation under $\pi(\cdot \mid S_{t+1})$, eliminating action-sampling variance:

$$
Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha \Big[R_{t+1} + \gamma \sum_{a'} \pi(a' \mid S_{t+1}) Q(S_{t+1}, a') - Q(S_t, A_t)\Big]
$$

   *(When $\pi$ is greedy, Expected SARSA reduces identically to Q-Learning!)*

### 3.3 Maximization Bias & Double Q-Learning (van Hasselt, 2010)
Because $\mathbb{E}[\max_a \hat{Q}(s, a)] \ge \max_a \mathbb{E}[\hat{Q}(s, a)]$ (by **Jensen's Inequality**, since $\max$ is convex!), Q-Learning systematically **overestimates** noisy Q-values.
**Double Q-Learning** maintains two independent tables $Q_1, Q_2$ (randomly updating one per step), decoupling **action selection** from **action evaluation**:

$$
Q_1(S_t, A_t) \leftarrow Q_1(S_t, A_t) + \alpha \Big[R_{t+1} + \gamma Q_2\big(S_{t+1},\ \arg\max_{a'} Q_1(S_{t+1}, a')\big) - Q_1(S_t, A_t)\Big]
$$

---

## 4. Worked Numericals (Step-by-Step)

### Numerical 1: SARSA vs. Q-Learning vs. Expected SARSA
At step $t$: $S_t = s_1, A_t = a_1, R_{t+1} = 5.0, S_{t+1} = s_2, A_{t+1} = a_2$. $\alpha = 0.2, \gamma = 0.9$.
Current estimates: $Q(s_1, a_1) = 10.0$, $Q(s_2, a_1) = 12.0, Q(s_2, a_2) = 4.0$, with $\pi(\cdot \mid s_2) = [0.9, 0.1]$.
1. **SARSA:** $10.0 + 0.2\big[5.0 + 0.9(4.0) - 10.0\big] = 10.0 + 0.2(-1.4) = \mathbf{9.72}$.
2. **Q-Learning:** $10.0 + 0.2\big[5.0 + 0.9(\max(12.0, 4.0)) - 10.0\big] = 10.0 + 0.2(5.8) = \mathbf{11.16}$.
3. **Expected SARSA:** $\mathbb{E}_\pi[Q(s_2, A')] = 0.9(12.0) + 0.1(4.0) = 11.2 \implies 10.0 + 0.2\big[5.0 + 0.9(11.2) - 10.0\big] = 10.0 + 0.2(5.08) = \mathbf{11.016}$.

---

### Numerical 2: TD(0) Batch vs. Online Update on a 2-Step Episode

Suppose $\gamma = 1.0, \alpha = 0.5$, $V(A) = 0, V(B) = 0$, and an episode goes $A \xrightarrow{r=0} B \xrightarrow{r=1} \text{Terminal}$. Compute the **online** TD(0) updates to $V(A)$ and $V(B)$.

**Solution:**
1. At step $A \to B$: $\delta_0 = 0 + 1.0(0) - 0 = 0 \implies V(A) \leftarrow 0 + 0.5(0) = \mathbf{0}$.
2. At step $B \to \text{Term}$: $\delta_1 = 1 + 0 - 0 = 1 \implies V(B) \leftarrow 0 + 0.5(1) = \mathbf{0.5}$.

### Numerical 3: Double Q-Learning Update to Avoid Maximization Bias

Given $Q_A(s', \cdot) = [4.0, 2.0]$ and $Q_B(s', \cdot) = [1.0, 5.0]$, reward $r = 1.0$, $\gamma = 0.9$, $\alpha = 0.5$, and current $Q_A(s, a) = 2.0$. We choose to update **$Q_A$**. Compute the Double Q-Learning target and new $Q_A(s, a)$.

**Solution:**
1. Select best next action using **$Q_A$**: $a^* = \arg\max_{a'} Q_A(s', a') = a_0$ (since $4.0 > 2.0$).
2. Evaluate $a_0$ using **$Q_B$**: $Q_B(s', a_0) = 1.0$.
3. Target: $y = 1.0 + 0.9(1.0) = \mathbf{1.9}$ (avoiding the biased max $4.0$).
4. Update: $Q_A(s, a) \leftarrow 2.0 + 0.5(1.9 - 2.0) = \mathbf{1.95}$.

---

## 5. Pitfalls & Summary Checklist
- **Pitfall:** Thinking Q-Learning needs Importance Sampling. Because Q-Learning updates a 1-step bootstrapped greedy target over $(S_t, A_t, R_{t+1}, S_{t+1})$ conditioned on $(S_t, A_t)$, it does **not** multiply by $\pi/b$!
- [ ] Why does Batch TD(0) converge to the Certainty-Equivalence MDP solution while Batch MC converges to the sample-mean minimizer?
- [ ] How does Double Q-Learning eliminate Maximization Bias?
