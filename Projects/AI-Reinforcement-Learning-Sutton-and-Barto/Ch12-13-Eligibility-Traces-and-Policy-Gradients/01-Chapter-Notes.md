# Chapters 12–13: Eligibility Traces & Policy Gradient Methods

| Field | Details |
| :--- | :--- |
| **Module** | [Sutton & Barto RL Index](../README.md) |
| **Book Chapters** | Ch. 12 (Eligibility Traces) & Ch. 13 (Policy Gradient Methods) |
| **Prerequisites** | [Ch 9–11 Function Approx & Deadly Triad](../Ch09-11-Function-Approximation-and-Deadly-Triad/01-Chapter-Notes.md) |
| **Companion Lab** | [ch12_13_policy_grad.py](ch12_13_policy_grad.py) |
| **Solved Numericals** | [02-Solved-Numericals.md](02-Solved-Numericals.md) |
| **Key Concepts** | $\lambda$-return, Eligibility traces $\mathbf{z}_t$, Policy Gradient Theorem, REINFORCE with baseline, Actor–Critic, PPO / GRPO bridge |

---

## 1. Chapter Overview & Visual Architecture

Chapters 12–13 complete the Sutton & Barto arc with two pillars of modern deep RL. Chapter 12 introduces **eligibility traces** to bridge TD($0$) and Monte Carlo online without storing $n$-step buffers, while Chapter 13 **parameterizes the policy $\pi_{\mathbf{\theta}}(a \mid s)$ directly** via the Policy Gradient Theorem—leading straight to REINFORCE, Actor–Critic, PPO, and GRPO.

```mermaid
flowchart LR
    PI["Parameterized Policy pi_theta(a given s)"] --> ACT["Sample Action A_t and Observe R_{t+1}, S_{t+1}"]
    ACT --> CRIT["Critic / Baseline (V_w or Group Mean)"]
    CRIT --> ADV["Advantage / TD Error (delta_t or G_t - b)"]
    ADV --> PG["Policy Gradient Update (theta += alpha * adv * grad log pi)"]
    PG --> PI
```

---

## 2. Beginner Intuition ("Why This Exists")

Value-based methods ($\arg\max_a Q(s, a)$) struggle with **continuous action spaces** (you cannot enumerate infinitely many torques) and **stochastic optimal policies** (like Rock-Paper-Scissors, where any deterministic policy loses). Policy gradient methods instead turn the knobs $\mathbf{\theta} \in \mathbb{R}^d$ of a differentiable probability distribution $\pi_{\mathbf{\theta}}(a \mid s)$ directly: actions that led to higher-than-expected returns get their log-probabilities nudged up!

Meanwhile, **eligibility traces** $\mathbf{z}_t \in \mathbb{R}^d$ act as a fading memory of which parameters recently contributed to predictions, assigning credit backward across many steps in a single online update.

---

## 3. Core Mathematics & Derivations

### 3.1 Eligibility Traces & $\lambda$-Return (Chapter 12)

The **$\lambda$-return** ($\lambda \in [0, 1]$) averages *all* $n$-step returns with geometric weights $(1 - \lambda)\lambda^{n-1}$:

$$
G_t^\lambda = (1 - \lambda) \sum_{n=1}^\infty \lambda^{n-1} G_{t:t+n}
$$

**Backward View (Eligibility Traces):** Maintain a trace vector $\mathbf{z}_t \in \mathbb{R}^d$ and update weights $\mathbf{w}_t \in \mathbb{R}^d$ online at every step:

$$
\mathbf{z}_t = \gamma \lambda \mathbf{z}_{t-1} + \nabla_{\mathbf{w}} \hat{v}(S_t, \mathbf{w}_t)
$$

$$
\mathbf{w}_{t+1} = \mathbf{w}_t + \alpha \delta_t \mathbf{z}_t, \qquad \delta_t = R_{t+1} + \gamma \hat{v}(S_{t+1}, \mathbf{w}_t) - \hat{v}(S_t, \mathbf{w}_t)
$$

Notice the extremes: $\lambda = 0$ recovers TD($0$), while $\lambda = 1$ recovers Monte Carlo!

### 3.2 The Policy Gradient Theorem, REINFORCE & Actor–Critic (Chapter 13)

Parameterize the policy $\pi_{\mathbf{\theta}}(a \mid s)$ with $\mathbf{\theta} \in \mathbb{R}^d$ and maximize expected return $J(\mathbf{\theta})$.

**The Policy Gradient Theorem (Log-Derivative Trick):**

$$
\nabla_{\mathbf{\theta}} J(\mathbf{\theta}) \propto \sum_s \mu(s) \sum_a q_\pi(s, a) \nabla_{\mathbf{\theta}} \pi_{\mathbf{\theta}}(a \mid s) = \mathbb{E}_\pi\!\left[ G_t \, \nabla_{\mathbf{\theta}} \ln \pi_{\mathbf{\theta}}(A_t \mid S_t) \right]
$$

1. **REINFORCE with Baseline:** Subtract a state-dependent baseline $b(S_t)$ (e.g., learned $V_{\mathbf{w}}(S_t)$) to slash variance **with zero bias**:

$$
\mathbf{\theta}_{t+1} = \mathbf{\theta}_t + \alpha \big(G_t - b(S_t)\big) \nabla_{\mathbf{\theta}} \ln \pi_{\mathbf{\theta}}(A_t \mid S_t)
$$

2. **One-Step Actor–Critic:** Replace the high-variance Monte Carlo return $G_t - b(S_t)$ with the TD error (1-step advantage estimate) $\delta_t = R_{t+1} + \gamma \hat{v}(S_{t+1}, \mathbf{w}) - \hat{v}(S_t, \mathbf{w})$:
   - **Bridge to PPO & GRPO:** PPO clips the probability ratio $\frac{\pi_{\mathbf{\theta}}(a \mid s)}{\pi_{\text{old}}(a \mid s)}$ with GAE($\lambda$); **GRPO** (used in LLM reasoning RL) drops the critic $V_{\mathbf{w}}$ and uses the **group-mean baseline** $\frac{r_i - \bar{r}}{\text{std}(r)}$!

### 3.3 Step-by-Step "Trivial" Details Explained

**Why does subtracting a baseline $b(S_t)$ add ZERO bias to $\nabla_{\mathbf{\theta}} J(\mathbf{\theta})$?**

Compute the expectation of the baseline term given $S_t = s$:

$$
\sum_a b(s) \nabla_{\mathbf{\theta}} \pi_{\mathbf{\theta}}(a \mid s) = b(s) \nabla_{\mathbf{\theta}} \underbrace{\sum_a \pi_{\mathbf{\theta}}(a \mid s)}_{= 1} = b(s) \nabla_{\mathbf{\theta}} (1) = \mathbf{0}
$$

Because action probabilities always sum to $1$, shifting returns by any function $b(s)$ of the state alone has expectation $\mathbf{0}$!

---

## 4. Algorithms, Failure Modes & Edge Cases

### Algorithm: REINFORCE with Baseline
1. Initialize policy parameters $\mathbf{\theta} \in \mathbb{R}^d$ and baseline weights $\mathbf{w} \in \mathbb{R}^{d'}$.
2. For each episode:
   - Generate trajectory $S_0, A_0, R_1, \dots, S_{T-1}, A_{T-1}, R_T$ following $\pi_{\mathbf{\theta}}$.
   - For $t = 0, \dots, T-1$:
     - Compute return $G \leftarrow \sum_{k=t+1}^T \gamma^{k-t-1} R_k$.
     - Advantage $\delta \leftarrow G - \hat{v}(S_t, \mathbf{w})$.
     - $\mathbf{w} \leftarrow \mathbf{w} + \alpha^{\mathbf{w}} \delta \nabla_{\mathbf{w}} \hat{v}(S_t, \mathbf{w})$.
     - $\mathbf{\theta} \leftarrow \mathbf{\theta} + \alpha^{\mathbf{\theta}} \gamma^t \delta \nabla_{\mathbf{\theta}} \ln \pi_{\mathbf{\theta}}(A_t \mid S_t)$.

### Failure Modes & Edge Cases
- **High Variance & Slow Convergence in Vanilla REINFORCE:** Without a baseline (or Actor–Critic), noisy $G_t$ causes wild gradient swings. Always center advantages or use GAE($\lambda$).
- **Policy Collapse (Premature Deterministic Policy):** If step size $\alpha^{\mathbf{\theta}}$ is too large, $\pi_{\mathbf{\theta}}(a \mid s) \to 1$ for an early lucky action and $\nabla_{\mathbf{\theta}} \ln \pi_{\mathbf{\theta}} \to \mathbf{0}$, killing exploration. Add an entropy bonus $\beta \mathcal{H}(\pi_{\mathbf{\theta}})$ or clip ratio updates (PPO).
- **Numerical Underflow in $\ln \pi_{\mathbf{\theta}}(a \mid s)$:** Never compute `log(softmax(logits))`; always use `log_softmax` (log-sum-exp trick) to avoid `log(0) = -inf`.

---

## 5. Lab & Companion Walkthrough

- **Python Lab ([ch12_13_policy_grad.py](ch12_13_policy_grad.py)):** Computes the softmax policy gradient $\nabla_{\mathbf{\theta}} \ln \pi_{\mathbf{\theta}}(a_1 \mid s) = \mathbf{e}_1 - \mathbf{\pi} = [0.3, -0.3]^\top$ for $\mathbf{\pi} = [0.7, 0.3]^\top$ and numerically verifies that $\sum_a \pi(a) b \nabla_{\mathbf{\theta}} \ln \pi(a) = \mathbf{0}$.
- **Solved Numericals ([02-Solved-Numericals.md](02-Solved-Numericals.md)):** Derives the softmax score function $\nabla_{\mathbf{\theta}} \ln \pi_{\mathbf{\theta}}(a \mid s)$ by hand.

---

## 6. Summary, Key Takeaways & Navigation

- **Eligibility traces** ($\mathbf{z}_t$) unify TD($0$) ($\lambda=0$) and Monte Carlo ($\lambda=1$) in a single online $O(d)$ update.
- **The Policy Gradient Theorem** enables direct optimization of stochastic or continuous policies via $\mathbb{E}_\pi[G_t \nabla_{\mathbf{\theta}} \ln \pi_{\mathbf{\theta}}(A_t \mid S_t)]$.
- **Baselines** $b(S_t)$ reduce variance with **zero bias**, forming the foundation of Actor–Critic, PPO, and GRPO.

← [Previous: Ch 9–11 Function Approx & Deadly Triad](../Ch09-11-Function-Approximation-and-Deadly-Triad/01-Chapter-Notes.md) | [Module Index](../README.md) | End of Module →
