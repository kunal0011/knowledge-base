# Chapters 5–6: Monte Carlo & Temporal-Difference (TD) Learning

| Field | Details |
| :--- | :--- |
| **Module** | [Sutton & Barto RL Index](../README.md) |
| **Book Chapters** | Ch. 5 (Monte Carlo Methods) & Ch. 6 (Temporal-Difference Learning) |
| **Prerequisites** | [Ch 4 Dynamic Programming](../Ch04-Dynamic-Programming/01-Chapter-Notes.md) |
| **Companion Lab** | [ch05_06_mc_td.py](ch05_06_mc_td.py) |
| **Solved Numericals** | [02-Solved-Numericals.md](02-Solved-Numericals.md) |
| **Key Concepts** | First/every-visit MC, Importance sampling, TD(0), SARSA (on-policy), Q-learning (off-policy), Double Q-learning |

---

## 1. Chapter Overview & Visual Architecture

Chapters 5–6 drop Dynamic Programming's requirement of a known transition model $p(s', r \mid s, a)$ and learn directly from **sampled experience**. Monte Carlo (MC) waits for complete episodes to average true returns, whereas Temporal-Difference (TD) learning **bootstraps** after a single step—yielding online, lower-variance updates for prediction and control.

```mermaid
flowchart LR
    EXP["Sampled Trajectory (S_t, A_t, R_{t+1}, S_{t+1})"] --> MC["Monte Carlo (Wait for G_t)"]
    EXP --> TD["TD(0) (Bootstrap R_{t+1} + gamma V(S_{t+1}))"]
    TD --> ON["On-Policy Control: SARSA (Uses A_{t+1})"]
    TD --> OFF["Off-Policy Control: Q-Learning (Uses max_a Q)"]
    OFF --> DBL["Double Q-Learning (Decouple Select & Eval)"]
```

---

## 2. Beginner Intuition ("Why This Exists")

Imagine learning how long your commute takes. **Monte Carlo** drives the entire route from home to work before updating your estimate of each intersection—zero bias, but you cannot learn mid-trip and random delays along the way create huge variance. **TD learning** updates your estimate of an intersection the moment you reach the *next* intersection, using your current estimate of the remaining drive.

For control (choosing actions), **SARSA** evaluates the policy it is actually executing (including exploration slips), while **Q-Learning** optimistically updates toward the best possible next action—allowing it to learn the optimal policy even while exploring randomly.

---

## 3. Core Mathematics & Derivations

Let $\mathbf{V} \in \mathbb{R}^{|\mathcal{S}|}$ and $\mathbf{Q} \in \mathbb{R}^{|\mathcal{S}| \times |\mathcal{A}|}$ be the tabular value tables.

### 3.1 Monte Carlo (MC) vs. TD(0) Prediction

- **Monte Carlo (Wait until episode ends):** Uses the actual sampled return $G_t = \sum_{k=0}^{T-t-1} \gamma^k R_{t+k+1}$:

$$
V(S_t) \leftarrow V(S_t) + \alpha \big[G_t - V(S_t)\big]
$$

  Unbiased ($\mathbb{E}[G_t] = v_\pi(S_t)$), high variance, and requires episodic tasks. For **off-policy** MC, weight returns by the importance sampling ratio $\rho_{t:T-1} = \prod_{k=t}^{T-1} \frac{\pi(A_k \mid S_k)}{b(A_k \mid S_k)}$.

- **TD(0) (Bootstrap after 1 step):** Replaces $G_t$ with the 1-step TD target:

$$
V(S_t) \leftarrow V(S_t) + \alpha \big[\underbrace{R_{t+1} + \gamma V(S_{t+1})}_{\text{TD Target}} - V(S_t)\big]
$$

  Biased (initially, while $V \neq v_\pi$), much lower variance, and works online on continuing tasks.

### 3.2 SARSA (On-Policy) vs. Q-Learning (Off-Policy) vs. Double Q-Learning

1. **SARSA (On-Policy):** Uses the **actual next action $A_{t+1}$** chosen by the behavior policy (e.g., $\epsilon$-greedy):

$$
Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha \big[ R_{t+1} + \gamma Q(S_{t+1}, A_{t+1}) - Q(S_t, A_t) \big]
$$

2. **Q-Learning (Off-Policy):** Uses $\max_a Q(S_{t+1}, a)$ to learn $q_*$ directly regardless of exploration:

$$
Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha \big[ R_{t+1} + \gamma \max_a Q(S_{t+1}, a) - Q(S_t, A_t) \big]
$$

3. **Maximization Bias & Double Q-Learning:** By Jensen's inequality, $\mathbb{E}[\max_a Q(s, a)] \ge \max_a \mathbb{E}[Q(s, a)]$, so Q-learning systematically overestimates noisy action values. **Double Q-Learning** decouples action selection and evaluation with two tables $\mathbf{Q}_1, \mathbf{Q}_2 \in \mathbb{R}^{|\mathcal{S}| \times |\mathcal{A}|}$ (updating each with probability $0.5$):

$$
Y_t = R_{t+1} + \gamma Q_2\big(S_{t+1}, \arg\max_a Q_1(S_{t+1}, a)\big)
$$

### 3.3 Step-by-Step "Trivial" Details Explained

**Why does Cliff Walking separate SARSA from Q-Learning?**

In Cliff Walking, an $\epsilon$-greedy agent occasionally takes a random downward action and slips off the cliff (receiving $-100$ reward). **Q-Learning** learns the shortest path right along the cliff edge (because $\max_a Q$ assumes optimal future actions), so during $\epsilon$-greedy training it repeatedly falls off! **SARSA** backs up the actual $\epsilon$-greedy next action $A_{t+1}$, accounting for its own exploration noise and learning the **safer upper path** away from the cliff.

---

## 4. Algorithms, Failure Modes & Edge Cases

### Algorithm: Tabular Q-Learning
1. Initialize $\mathbf{Q}(s, a)$ arbitrarily (and $\mathbf{Q}(\text{terminal}, \cdot) = 0$).
2. For each episode:
   - Initialize $S$.
   - While $S$ is not terminal:
     - Choose $A$ from $S$ using policy derived from $\mathbf{Q}$ (e.g., $\epsilon$-greedy).
     - Take $A$, observe $R, S'$.
     - $Q(S, A) \leftarrow Q(S, A) + \alpha [R + \gamma \max_a Q(S', a) - Q(S, A)]$.
     - $S \leftarrow S'$.

### Failure Modes & Edge Cases
- **Importance Sampling Variance Explosion:** Ordinary off-policy MC importance sampling ratios $\prod_k \frac{\pi(A_k \mid S_k)}{b(A_k \mid S_k)}$ can have infinite variance; weighted importance sampling reduces variance at the cost of finite-sample bias.
- **Maximization Bias in Q-Learning:** Noisy rewards cause $\max_a Q(S', a)$ to chase positive noise spikes (solved by Double Q-Learning).
- **Non-GLIE Exploration:** If $\epsilon$ does not decay (or if $\alpha$ does not satisfy Robbins–Monro conditions $\sum \alpha_t = \infty, \sum \alpha_t^2 < \infty$), tabular Q-learning oscillates around $q_*$ instead of converging.

---

## 5. Lab & Companion Walkthrough

- **Python Lab ([ch05_06_mc_td.py](ch05_06_mc_td.py)):** Computes single-step SARSA ($1.95$) vs. Q-Learning ($3.30$) updates when $A_{t+1}$ is suboptimal ($Q=1.0$) while $\max_a Q = 4.0$.
- **Solved Numericals ([02-Solved-Numericals.md](02-Solved-Numericals.md)):** Solves Sutton & Barto Example 6.4 (Batch TD(0) vs. MC on a 2-state chain, showing TD finds the certainty-equivalence MLE) and the SARSA vs. Q-Learning update.

---

## 6. Summary, Key Takeaways & Navigation

- **MC** uses unbiased full returns $G_t$ (high variance, episodic only); **TD(0)** bootstraps 1 step ahead (lower variance, online).
- **SARSA** is on-policy and learns a safe policy under exploration noise; **Q-Learning** is off-policy and targets $q_*$ directly.
- **Double Q-Learning** eliminates maximization bias by separating $\arg\max$ selection ($\mathbf{Q}_1$) from value evaluation ($\mathbf{Q}_2$).

← [Previous: Ch 4 Dynamic Programming](../Ch04-Dynamic-Programming/01-Chapter-Notes.md) | [Module Index](../README.md) | [Next: Ch 7–8 n-Step Bootstrapping & Dyna](../Ch07-08-nStep-Bootstrapping-and-Dyna/01-Chapter-Notes.md) →
