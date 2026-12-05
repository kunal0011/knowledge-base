# Chapters 5–6: Monte Carlo & Temporal-Difference (TD) Learning

> **Reference:** Sutton & Barto, *RL*, Ch. 5–6  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch05_06_mc_td.py](ch05_06_mc_td.py)

---

## 1. Monte Carlo (MC) vs. TD(0)

- **Monte Carlo (Wait until episode ends):** $V(S_t) \leftarrow V(S_t) + \alpha [G_t - V(S_t)]$. Unbiased, high variance, requires episodic tasks.
- **TD(0) (Bootstrap after 1 step!):** $V(S_t) \leftarrow V(S_t) + \alpha \big[\underbrace{R_{t+1} + \gamma V(S_{t+1})}_{\text{TD Target}} - V(S_t)\big]$. Lower variance, works online on continuing tasks!

---

## 2. SARSA (On-Policy) vs. Q-Learning (Off-Policy) vs. Double Q-Learning

1. **SARSA (On-Policy):** Uses the **actual next action $A_{t+1}$** chosen by the behavior policy (e.g. $\epsilon$-greedy):

$$
Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha \big[ R_{t+1} + \gamma Q(S_{t+1}, A_{t+1}) - Q(S_t, A_t) \big]
$$

2. **Q-Learning (Off-Policy):** Uses $\max_a Q(S_{t+1}, a)$ (learns $q_*$ directly regardless of exploration!):

$$
Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha \big[ R_{t+1} + \gamma \max_a Q(S_{t+1}, a) - Q(S_t, A_t) \big]
$$

3. **Maximization Bias & Double Q-Learning:** Since $\mathbb{E}[\max_a Q(s, a)] \ge \max_a \mathbb{E}[Q(s, a)]$, Q-learning overestimates noisy values! **Double Q-Learning** decouples selection and evaluation with two tables $Q_1, Q_2$: $Y_t = R_{t+1} + \gamma Q_2(S_{t+1}, \arg\max_a Q_1(S_{t+1}, a))$.

---

## 3. Step-by-Step "Trivial" Details Explained

- **Why does Cliff Walking separate SARSA from Q-Learning?**
  In Cliff Walking, an $\epsilon$-greedy agent occasionally slips off the cliff! **Q-Learning** learns the shortest path right along the cliff edge (assuming optimal future actions), so during training it keeps falling off! **SARSA** accounts for its own $\epsilon$-greedy exploration noise and learns the **safer upper path** away from the cliff.
