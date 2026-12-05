# Chapters 1–2: Multi-Armed Bandits & Exploration vs. Exploitation

| Field | Details |
| :--- | :--- |
| **Module** | [Sutton & Barto RL Index](../README.md) |
| **Book Chapters** | Ch. 1 (Introduction) & Ch. 2 (Multi-Armed Bandits) |
| **Prerequisites** | Basic probability & expectation ([Stat 110](../../AI-Probability-Blitzstein-Hwang-Stat110/README.md)) |
| **Companion Lab** | [ch01_02_bandits.py](ch01_02_bandits.py) |
| **Solved Numericals** | [02-Solved-Numericals.md](02-Solved-Numericals.md) |
| **Key Concepts** | Action-value $q_*(a)$, Incremental update, $\epsilon$-greedy, Optimistic initial values, UCB, Gradient bandits |

---

## 1. Chapter Overview & Visual Architecture

Multi-armed bandits isolate the **evaluative feedback** core of reinforcement learning in a single-state setting: an agent repeatedly chooses among $k$ actions without changing the environment state. Solving this exploration-versus-exploitation tradeoff establishes the incremental update and exploration mechanisms reused throughout full Markov Decision Processes in later chapters.

```mermaid
flowchart LR
    A["Agent Policy (Select Arm A_t)"] --> B["Environment (Sample Reward R_t)"]
    B --> C["Incremental Update (Q_t and N_t)"]
    C --> D{"Exploration Strategy"}
    D -- "epsilon-greedy" --> A
    D -- "UCB Bonus" --> A
    D -- "Softmax Preferences" --> A
```

---

## 2. Beginner Intuition ("Why This Exists")

Imagine walking into a casino with $k$ slot machines (arms), each paying out random rewards with an unknown mean $q_*(a)$. If you only pull the machine that looked best on your first try (**pure exploitation**), you can easily get stuck on a mediocre arm forever. If you pull machines uniformly at random (**pure exploration**), you learn their true means but waste most pulls on bad arms.

Bandit algorithms balance **exploiting** what currently looks best with **exploring** uncertain arms—without storing the entire history of past rewards.

---

## 3. Core Mathematics & Derivations

You face $k$ actions with unknown expected rewards $q_*(a) = \mathbb{E}[R_t \mid A_t = a]$. Let $\mathbf{Q}_t \in \mathbb{R}^k$ denote the vector of action-value estimates at step $t$, $\mathbf{N}_t \in \mathbb{Z}_{\ge 0}^k$ the action counts, and $\mathbf{H}_t \in \mathbb{R}^k$ the action preferences.

### 3.1 Incremental Sample-Average Update

Maintaining $Q_n(a)$ as the average of $n-1$ past rewards requires $O(1)$ memory per arm:

$$
Q_{n+1} = Q_n + \frac{1}{n}\big(R_n - Q_n\big)
$$

This follows the universal RL update pattern:

$$
\text{NewEstimate} \leftarrow \text{OldEstimate} + \text{StepSize}\,\big[\text{Target} - \text{OldEstimate}\big]
$$

For **non-stationary** problems where $q_*(a)$ drifts over time, replace $\frac{1}{n}$ with a constant step size $\alpha \in (0, 1]$ to weight recent rewards exponentially:

$$
Q_{n+1} = (1 - \alpha)^n Q_1 + \sum_{i=1}^n \alpha(1 - \alpha)^{n-i} R_i
$$

### 3.2 Step-by-Step "Trivial" Details Explained

**Why does $Q_{n+1} = \frac{1}{n}\sum_{i=1}^n R_i$ equal $Q_n + \frac{1}{n}(R_n - Q_n)$?**

Since $Q_n = \frac{1}{n-1}\sum_{i=1}^{n-1} R_i$, we have $\sum_{i=1}^{n-1} R_i = (n - 1) Q_n$:

$$
Q_{n+1} = \frac{1}{n}\big(R_n + (n - 1) Q_n\big) = \frac{1}{n}\big(R_n + n Q_n - Q_n\big) = Q_n + \frac{1}{n}(R_n - Q_n)
$$

### 3.3 Three Exploration Algorithms

1. **$\epsilon$-Greedy:** Pick $\arg\max_a Q_t(a)$ with probability $1 - \epsilon$, and sample uniformly from all $k$ actions with probability $\epsilon$.
2. **Upper Confidence Bound (UCB):** Pick the action with the highest optimistic upper bound:

$$
A_t = \arg\max_a \left[ Q_t(a) + c \sqrt{\frac{\ln t}{N_t(a)}} \right]
$$

*(Notice: untried actions with $N_t(a) = 0$ are treated as having an infinite bonus and are selected first.)*

3. **Gradient Bandit (Softmax Policy + Baseline):** Parameterize a stochastic policy $\mathbf{\pi}_t \in \Delta^{k-1}$ from preferences $\mathbf{H}_t \in \mathbb{R}^k$:

$$
\pi_t(a) = \frac{e^{H_t(a)}}{\sum_{b=1}^k e^{H_t(b)}}
$$

Using the average reward baseline $\bar{R}_t$, update preferences via stochastic gradient ascent:

$$
H_{t+1}(A_t) = H_t(A_t) + \alpha(R_t - \bar{R}_t)\big(1 - \pi_t(A_t)\big)
$$

$$
H_{t+1}(a) = H_t(a) - \alpha(R_t - \bar{R}_t)\pi_t(a) \quad \text{for } a \neq A_t
$$

---

## 4. Algorithms, Failure Modes & Edge Cases

### Algorithm: $\epsilon$-Greedy / UCB Bandit Loop
1. Initialize $Q(a) \leftarrow Q_0$ and $N(a) \leftarrow 0$ for all $a \in \{1, \dots, k\}$.
2. For $t = 1, 2, \dots$:
   - Select $A_t$ via $\epsilon$-greedy or UCB.
   - Observe reward $R_t$.
   - Increment $N(A_t) \leftarrow N(A_t) + 1$.
   - Update $Q(A_t) \leftarrow Q(A_t) + \frac{1}{N(A_t)}(R_t - Q(A_t))$ (or constant $\alpha$).

### Failure Modes & Edge Cases
- **Constant $\epsilon$ Never Stops Exploring:** With fixed $\epsilon > 0$, even after identifying $a^*$, the agent still takes suboptimal actions $\epsilon$ fraction of the time; decaying $\epsilon_t$ or using UCB avoids asymptotic linear regret in stationary tasks.
- **Sample Average Fails on Non-Stationary Bandits:** Step size $\frac{1}{n} \to 0$ locks in stale early rewards. Use constant $\alpha \in (0, 1]$ when reward distributions drift.
- **UCB Division by Zero ($N_t(a) = 0$):** Always pull each arm once before applying $\sqrt{\frac{\ln t}{N_t(a)}}$, or treat $N_t(a) = 0$ as $+\infty$.
- **Softmax Overflow in Gradient Bandits:** Subtract $\max_b H_t(b)$ before exponentiating $\exp(H_t(a) - \max_b H_t(b))$ to prevent floating-point `inf`/`NaN`.

---

## 5. Lab & Companion Walkthrough

- **Python Lab ([ch01_02_bandits.py](ch01_02_bandits.py)):** Verifies that the $O(1)$-memory incremental update matches `np.mean(rewards)` exactly and demonstrates UCB action selection favoring an under-explored arm (`N=2`) over a higher-mean, heavily sampled arm (`N=8`).
- **Solved Numericals ([02-Solved-Numericals.md](02-Solved-Numericals.md)):** Walks through a concrete UCB calculation comparing two arms step by step.

---

## 6. Summary, Key Takeaways & Navigation

- **Incremental updates** compute exact running averages in $O(1)$ space and generalize to non-stationary tracking via constant $\alpha$.
- **$\epsilon$-greedy** explores blindly; **UCB** directs exploration toward uncertain arms proportional to $\sqrt{\ln t / N_t(a)}$.
- **Gradient bandits** learn relative action preferences $\mathbf{H}_t \in \mathbb{R}^k$ using a reward baseline $\bar{R}_t$ to reduce update variance—foreshadowing policy gradients in Chapter 13.

← Start of Module | [Module Index](../README.md) | [Next: Ch 3 Finite MDPs & Bellman Equations](../Ch03-Finite-MDPs-and-Bellman-Equations/01-Chapter-Notes.md) →
