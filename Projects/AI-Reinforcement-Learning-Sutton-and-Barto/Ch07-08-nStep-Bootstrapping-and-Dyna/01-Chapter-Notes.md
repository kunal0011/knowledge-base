# Chapters 7–8: $n$-Step Bootstrapping & Dyna Planning

| Field | Details |
| :--- | :--- |
| **Module** | [Sutton & Barto RL Index](../README.md) |
| **Book Chapters** | Ch. 7 ($n$-Step Bootstrapping) & Ch. 8 (Planning and Learning with Tabular Methods) |
| **Prerequisites** | [Ch 5–6 Monte Carlo & TD Learning](../Ch05-06-Monte-Carlo-and-TD-Learning/01-Chapter-Notes.md) |
| **Companion Lab** | [ch07_08_dyna.py](ch07_08_dyna.py) |
| **Solved Numericals** | [02-Solved-Numericals.md](02-Solved-Numericals.md) |
| **Key Concepts** | $n$-step return $G_{t:t+n}$, Error reduction property, Model-based vs. model-free RL, Dyna-Q |

---

## 1. Chapter Overview & Visual Architecture

Chapters 7–8 bridge two fundamental divides in reinforcement learning. Chapter 7 unifies 1-step TD and full-episode Monte Carlo into a single spectrum via **$n$-step bootstrapping**, while Chapter 8 unifies **model-free learning** and **model-based planning** in the **Dyna-Q** architecture.

```mermaid
flowchart LR
    REAL["Real Experience (S, A, R, S')"] --> DRL["Direct RL (Update Q(S, A))"]
    REAL --> MOD["Model Learning (Store R, S' in Model)"]
    MOD --> PLAN["Planning (Sample n Simulated Steps)"]
    PLAN --> DRL
    DRL --> POL["Acting Policy (epsilon-greedy on Q)"]
```

---

## 2. Beginner Intuition ("Why This Exists")

1-step TD($0$) updates immediately using a potentially inaccurate neighbor estimate, whereas Monte Carlo waits until the end of the episode. **$n$-step TD** lets you choose the sweet spot in between: wait $n$ real rewards, then bootstrap! Empirically, intermediate $n$ (e.g., $n = 4$ or $8$) almost always beats both extremes ($n=1$ and $n=\infty$).

Meanwhile, real environment interactions can be expensive (e.g., robot wear or slow simulators). **Dyna-Q** squeezes extra learning out of every real transition by storing it in a **learned model** and running $n$ cheap simulated Q-learning updates ("planning") between real steps.

---

## 3. Core Mathematics & Derivations

Let $\mathbf{V}_t \in \mathbb{R}^{|\mathcal{S}|}$ and $\mathbf{Q} \in \mathbb{R}^{|\mathcal{S}| \times |\mathcal{A}|}$ be the tabular value tables.

### 3.1 $n$-Step Bootstrapping (Chapter 7)

The **$n$-step return** $G_{t:t+n}$ unifies TD(0) ($n = 1$) and Monte Carlo ($n = \infty$):

$$
G_{t:t+n} = R_{t+1} + \gamma R_{t+2} + \dots + \gamma^{n-1} R_{t+n} + \gamma^n V_{t+n-1}(S_{t+n})
$$

For $t + n \ge T$ (past episode termination), $G_{t:t+n} = G_t$ (the full Monte Carlo return). The $n$-step TD update is applied at time $t + n$:

$$
V_{t+n}(S_t) = V_{t+n-1}(S_t) + \alpha \big[G_{t:t+n} - V_{t+n-1}(S_t)\big]
$$

For **off-policy** $n$-step SARSA, multiply the TD error by the $n$-step importance sampling ratio $\rho_{t+1:t+n} = \prod_{k=t+1}^{\min(t+n, T-1)} \frac{\pi(A_k \mid S_k)}{b(A_k \mid S_k)}$.

### 3.2 Step-by-Step "Trivial" Details Explained

**Why does $G_{t:t+n}$ satisfy the error reduction property?**

Taking the expectation of $G_{t:t+n}$ under $\pi$ and comparing to $v_\pi(s) = \mathbb{E}_\pi[R_{t+1} + \dots + \gamma^{n-1}R_{t+n} + \gamma^n v_\pi(S_{t+n}) \mid S_t = s]$, all $n$ reward terms cancel identically:

$$
\max_s \big| \mathbb{E}_\pi[G_{t:t+n} \mid S_t = s] - v_\pi(s) \big| = \max_s \big| \gamma^n \mathbb{E}_\pi[V(S_{t+n}) - v_\pi(S_{t+n}) \mid S_t = s] \big| \le \gamma^n \max_s |V(s) - v_\pi(s)|
$$

Every extra real step shrinks the worst-case bootstrap bias by another factor of $\gamma$!

### 3.3 Planning & Learning Unified: Dyna-Q (Chapter 8)

- **Direct RL:** Real transition $(S, A, R, S')$ updates $Q(S, A)$ via Q-learning.
- **Model Learning:** Store $\text{Model}(S, A) \leftarrow (R, S')$ (deterministic tabular model) or transition counts (stochastic model).
- **Planning ($n$ loops per real step):** Sample a previously visited $(S_{\text{sim}}, A_{\text{sim}})$, query $(R_{\text{sim}}, S'_{\text{sim}}) \leftarrow \text{Model}(S_{\text{sim}}, A_{\text{sim}})$, and run a Q-learning update on $(S_{\text{sim}}, A_{\text{sim}}, R_{\text{sim}}, S'_{\text{sim}})$.

---

## 4. Algorithms, Failure Modes & Edge Cases

### Algorithm: Tabular Dyna-Q
1. Initialize $\mathbf{Q}(s, a)$ and $\text{Model}(s, a)$ for all $s \in \mathcal{S}, a \in \mathcal{A}$.
2. Loop forever:
   - $S \leftarrow$ current state; $A \leftarrow \epsilon\text{-greedy}(S, \mathbf{Q})$.
   - Take $A$, observe $R, S'$.
   - **Direct RL:** $Q(S, A) \leftarrow Q(S, A) + \alpha [R + \gamma \max_a Q(S', a) - Q(S, A)]$.
   - **Model Update:** $\text{Model}(S, A) \leftarrow R, S'$.
   - **Planning:** Repeat $n$ times:
     - $S_{\text{sim}} \leftarrow$ random previously observed state; $A_{\text{sim}} \leftarrow$ random action previously taken in $S_{\text{sim}}$.
     - $R_{\text{sim}}, S'_{\text{sim}} \leftarrow \text{Model}(S_{\text{sim}}, A_{\text{sim}})$.
     - $Q(S_{\text{sim}}, A_{\text{sim}}) \leftarrow Q(S_{\text{sim}}, A_{\text{sim}}) + \alpha [R_{\text{sim}} + \gamma \max_a Q(S'_{\text{sim}}, a) - Q(S_{\text{sim}}, A_{\text{sim}})]$.

### Failure Modes & Edge Cases
- **Changing Environments (Stale Model in Dyna-Q):** If the environment changes (e.g., a shortcut opens or a path is blocked), Dyna-Q's deterministic model keeps planning over stale transitions unless the agent re-explores. **Dyna-Q+** fixes this by adding a time-based exploration bonus $\kappa \sqrt{\tau}$ for state-action pairs not tried in $\tau$ steps.
- **$n$-Step Delay & Memory:** $n$-step updates cannot execute until $t + n$ (requiring a circular buffer of length $n$); if $n$ is too large, variance approaches Monte Carlo.
- **Model Compounding Errors:** In non-tabular / learned neural models, planning with long rollouts amplifies single-step model errors (why Dyna-style planning typically uses short rollouts or prioritized sweeping).

---

## 5. Lab & Companion Walkthrough

- **Python Lab ([ch07_08_dyna.py](ch07_08_dyna.py)):** Verifies exact 1-step ($G_{0:1} = 7.0$) vs. 3-step ($G_{0:3} = 4.0$) return targets with $\gamma = 0.5$.
- **Solved Numericals ([02-Solved-Numericals.md](02-Solved-Numericals.md)):** Computes the same 1-step and 3-step returns by hand to illustrate how extra real rewards override inaccurate initial bootstrap values.

---

## 6. Summary, Key Takeaways & Navigation

- **$n$-step returns** form a smooth bridge between TD(0) ($n=1$) and Monte Carlo ($n=\infty$), with worst-case bootstrap bias shrinking as $\gamma^n$.
- **Dyna-Q** reuses real experience twice: once for direct model-free updates, and again to build a model for $n$ simulated planning updates per step.
- **Exploration in planning** matters: when the world changes, bonuses like Dyna-Q+ prevent the agent from trusting an outdated model.

← [Previous: Ch 5–6 Monte Carlo & TD Learning](../Ch05-06-Monte-Carlo-and-TD-Learning/01-Chapter-Notes.md) | [Module Index](../README.md) | [Next: Ch 9–11 Function Approx & Deadly Triad](../Ch09-11-Function-Approximation-and-Deadly-Triad/01-Chapter-Notes.md) →
