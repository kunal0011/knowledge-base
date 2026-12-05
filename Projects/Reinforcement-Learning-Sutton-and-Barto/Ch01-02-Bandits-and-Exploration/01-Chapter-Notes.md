# Chapters 1–2: Multi-Armed Bandits & Exploration vs. Exploitation

> **Reference:** Sutton & Barto, *RL*, Ch. 1–2  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch01_02_bandits.py](ch01_02_bandits.py)

---

## 1. Exploration vs. Exploitation & Incremental Updates

You face $k$ slot machines (actions) with unknown expected rewards $q_*(a) = \mathbb{E}[R_t \mid A_t = a]$.
- **Incremental Sample-Average Update (No need to store all past rewards!):**

$$
Q_{n+1} = Q_n + \frac{1}{n}\big(R_n - Q_n\big) \quad (\text{NewEstimate} \leftarrow \text{OldEstimate} + \text{StepSize}[\text{Target} - \text{OldEstimate}])
$$

  *(For non-stationary problems, replace $\frac{1}{n}$ with constant $\alpha \in (0, 1]$ to weight recent rewards exponentially!)*

---

## 2. Three Exploration Algorithms

1. **$\epsilon$-Greedy:** Pick $\arg\max_a Q_t(a)$ with prob $1 - \epsilon$, random action with prob $\epsilon$.
2. **Upper Confidence Bound (UCB):** Pick the action with highest **optimistic upper bound**:

$$
A_t = \arg\max_a \left[ Q_t(a) + c \sqrt{\frac{\ln t}{N_t(a)}} \right]
$$

   *(Notice: untried actions $N_t(a) = 0$ have $\infty$ bonus and are tried first!)*
3. **Gradient Bandit (Softmax Policy + Baseline):** Learn preferences $H_t(a)$ with $\pi_t(a) = \frac{e^{H_t(a)}}{\sum_b e^{H_t(b)}}$, updating $H_{t+1}(A_t) = H_t(A_t) + \alpha(R_t - \bar{R}_t)(1 - \pi_t(A_t))$ and $H_{t+1}(a) = H_t(a) - \alpha(R_t - \bar{R}_t)\pi_t(a)$ for $a \neq A_t$.

---

## 3. Step-by-Step "Trivial" Details Explained

- **Why does $Q_{n+1} = \frac{1}{n}\sum_{i=1}^n R_i$ equal $Q_n + \frac{1}{n}(R_n - Q_n)$?**
  Since $Q_n = \frac{1}{n-1}\sum_{i=1}^{n-1} R_i$, we have $\sum_{i=1}^{n-1} R_i = (n - 1) Q_n$:

$$
Q_{n+1} = \frac{1}{n}\big(R_n + (n - 1) Q_n\big) = \frac{1}{n}\big(R_n + n Q_n - Q_n\big) = Q_n + \frac{1}{n}(R_n - Q_n)
$$
