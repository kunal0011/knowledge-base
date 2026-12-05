# Week 02: Markov Decision Processes (MDPs), Returns & Bellman Equations

> **Navigation:** [← Week 01](../Week-01-Foundations-and-Bandits/01-Lecture-Notes.md) | [Course Home](../README.md) | [Week 02 Quiz & Solutions](./02-Weekly-Quiz-and-Solutions.md) | [PyTorch Lab](./week02_mdp_bellman_pytorch.py)

---

## 1. Intuition & Motivation: Why Bandits Are Not Enough

In Week 1, we studied **Multi-Armed Bandits**, where every action immediately yields a reward and the world resets to the exact same state. Real-world sequential decision problems—playing chess, controlling a robot arm, managing a data-center cooling loop, or generating a multi-step mathematical proof in an LLM—are fundamentally different for two reasons:
1. **State Transitions:** Your action $A_t$ changes the environment's state $S_{t+1}$, which restricts or enables what you can do next.
2. **Delayed Consequences:** Taking a seemingly low-reward (or even negative-reward) action now—like sacrificing a pawn in chess or paying for compute—may unlock massive rewards 20 steps later.

**Markov Decision Processes (MDPs)** provide the universal mathematical language for sequential decision-making under uncertainty.

---

## 2. Key Idea & Visual Architecture

```mermaid
flowchart LR
    Agent["Agent (Policy π)"] -- "Action A_t" --> Env["Environment (P, R)"]
    Env -- "Next State S_{t+1}" --> Agent
    Env -- "Scalar Reward R_{t+1}" --> Agent
```

- **Key Idea 1 (Markov Property):** The current state $S_t$ is a *sufficient statistic* of the entire history $(S_0, A_0, \dots, S_t)$. You don't need to remember *how* you got to $S_t$ to predict the future.
- **Key Idea 2 (Recursive Value):** The value of being in state $s$ today equals the **immediate expected reward** plus the **discounted value of where you land tomorrow**. This single recursive insight produces the **Bellman Equations**.

---

## 3. Rigorous Mathematical Formulation

### 3.1 The 5-Tuple MDP
A finite MDP is defined by $\mathcal{M} = (\mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma)$:
- $\mathcal{S}$: Finite set of states.
- $\mathcal{A}$: Finite set of actions.
- $\mathcal{P}(s' \mid s, a) \triangleq \mathbb{P}(S_{t+1} = s' \mid S_t = s, A_t = a)$: State transition probability kernel, satisfying $\sum_{s' \in \mathcal{S}} \mathcal{P}(s' \mid s, a) = 1$.
- $\mathcal{R}(s, a) \triangleq \mathbb{E}[R_{t+1} \mid S_t = s, A_t = a]$: Expected immediate reward function.
- $\gamma \in [0, 1)$: Discount factor.

### 3.2 Why Do We Discount ($\gamma < 1$)?
1. **Mathematical Convergence:** If rewards are bounded ($|R_t| \le R_{\max}$), the infinite sum $\sum_{k=0}^\infty \gamma^k R_{t+k+1}$ is guaranteed finite and bounded by $\frac{R_{\max}}{1 - \gamma}$.
2. **Uncertainty & Financial Preference:** Future transitions carry compounding uncertainty; a reward today is worth more than the same reward 100 steps later.
3. **Avoids Cyclic Loops:** In continuing tasks, $\gamma < 1$ prevents infinite cycles of zero-net-reward from having undefined values.

### 3.3 Returns, Policies & Value Functions
- **Discounted Return:**

$$
G_t \triangleq R_{t+1} + \gamma R_{t+2} + \gamma^2 R_{t+3} + \dots = \sum_{k=0}^\infty \gamma^k R_{t+k+1} = R_{t+1} + \gamma G_{t+1}
$$

- **Stochastic Policy:** $\pi(a \mid s) \triangleq \mathbb{P}(A_t = a \mid S_t = s)$.
- **State-Value Function:** $V^\pi(s) \triangleq \mathbb{E}_\pi[G_t \mid S_t = s]$.
- **Action-Value Function:** $Q^\pi(s, a) \triangleq \mathbb{E}_\pi[G_t \mid S_t = s, A_t = a]$.
- **Connecting $V^\pi$ and $Q^\pi$:** By the Law of Total Expectation over $A_t \sim \pi(\cdot \mid s)$:

$$
V^\pi(s) = \sum_{a \in \mathcal{A}} \pi(a \mid s)\, Q^\pi(s, a)
$$

---

## 4. First-Principles Derivations

### Derivation 2.1: The Bellman Expectation Equation for $V^\pi(s)$
Start from the definition of $V^\pi(s)$ and substitute $G_t = R_{t+1} + \gamma G_{t+1}$:

$$
\begin{aligned}
V^\pi(s) &= \mathbb{E}_\pi\big[G_t \mid S_t = s\big] \\
&= \mathbb{E}_\pi\big[R_{t+1} + \gamma G_{t+1} \mid S_t = s\big] \\
&= \sum_{a \in \mathcal{A}} \pi(a \mid s) \left( \mathbb{E}[R_{t+1} \mid S_t = s, A_t = a] + \gamma \sum_{s' \in \mathcal{S}} \mathcal{P}(s' \mid s, a)\, \mathbb{E}_\pi[G_{t+1} \mid S_{t+1} = s', S_t = s, A_t = a] \right)
\end{aligned}
$$

By the **Markov Property**, $\mathbb{E}_\pi[G_{t+1} \mid S_{t+1} = s', S_t = s, A_t = a] = \mathbb{E}_\pi[G_{t+1} \mid S_{t+1} = s'] = V^\pi(s')$. Therefore:

$$
V^\pi(s) = \sum_{a \in \mathcal{A}} \pi(a \mid s) \left[ \mathcal{R}(s, a) + \gamma \sum_{s' \in \mathcal{S}} \mathcal{P}(s' \mid s, a) V^\pi(s') \right] \quad \blacksquare
$$

### Derivation 2.2: Closed-Form Matrix Solution & Spectral Invertibility
Define the policy-induced reward vector $\mathbf{r}^\pi \in \mathbb{R}^{|\mathcal{S}|}$ and transition matrix $\mathbf{P}^\pi \in \mathbb{R}^{|\mathcal{S}| \times |\mathcal{S}|}$:

$$
r^\pi_s = \sum_a \pi(a \mid s)\mathcal{R}(s, a), \qquad P^\pi_{s, s'} = \sum_a \pi(a \mid s)\mathcal{P}(s' \mid s, a)
$$

Then the Bellman Expectation Equation is a linear system:

$$
\mathbf{v}^\pi = \mathbf{r}^\pi + \gamma \mathbf{P}^\pi \mathbf{v}^\pi \implies (\mathbf{I} - \gamma \mathbf{P}^\pi)\mathbf{v}^\pi = \mathbf{r}^\pi \implies \mathbf{v}^\pi = (\mathbf{I} - \gamma \mathbf{P}^\pi)^{-1} \mathbf{r}^\pi
$$

**Why is $(\mathbf{I} - \gamma \mathbf{P}^\pi)$ always invertible for $\gamma < 1$?**
Because $\mathbf{P}^\pi$ is row-stochastic ($\sum_{s'} P^\pi_{s, s'} = 1, P^\pi_{s,s'} \ge 0$), its $L_\infty$ operator norm is $\|\mathbf{P}^\pi\|_\infty = 1$, so every eigenvalue $\lambda_i$ satisfies $|\lambda_i| \le 1$ (Gershgorin / Perron–Frobenius). Multiplying by $\gamma < 1$ gives $|\gamma \lambda_i| \le \gamma < 1$, so $1$ is never an eigenvalue of $\gamma \mathbf{P}^\pi$, guaranteeing $\det(\mathbf{I} - \gamma \mathbf{P}^\pi) \ne 0$. $\blacksquare$

### Derivation 2.3: Bellman Optimality Equations ($V^*$ and $Q^*$)
Define $V^*(s) \triangleq \max_\pi V^\pi(s)$ and $Q^*(s, a) \triangleq \max_\pi Q^\pi(s, a)$. Since the optimal policy acts greedily at every step:

$$
V^*(s) = \max_{a \in \mathcal{A}} Q^*(s, a) = \max_{a \in \mathcal{A}} \left[ \mathcal{R}(s, a) + \gamma \sum_{s' \in \mathcal{S}} \mathcal{P}(s' \mid s, a) V^*(s') \right]
$$

$$
Q^*(s, a) = \mathcal{R}(s, a) + \gamma \sum_{s' \in \mathcal{S}} \mathcal{P}(s' \mid s, a) \max_{a' \in \mathcal{A}} Q^*(s', a')
$$

Notice that unlike $\mathbf{v}^\pi$, the optimality equations are **non-linear** (due to $\max_a$) and cannot be solved by a single matrix inversion!

---

## 5. Research Context & Landmark Connections
- **Bellman (1957), *Dynamic Programming*:** Introduced the Principle of Optimality—an optimal policy has the property that whatever the initial state and decision are, the remaining decisions must constitute an optimal policy with regard to the state resulting from the first decision.
- **Reward Shaping (Ng, Harada & Russell, 1999):** Adding a potential-based shaping reward $F(s, a, s') = \gamma \Phi(s') - \Phi(s)$ preserves the exact set of optimal policies $\pi^*$, whereas arbitrary reward shaping can create reward-hacking cycles!

---

## 6. Worked Numericals (Step-by-Step)

### Numerical 1: Exact Matrix Bellman Inversion for a 2-State MDP
Let $\mathcal{S} = \{s_1, s_2\}$, $\gamma = 0.5$, $\mathbf{r}^\pi = \begin{bmatrix} 2 \\ 4 \end{bmatrix}$, and $\mathbf{P}^\pi = \begin{bmatrix} 0.6 & 0.4 \\ 0.2 & 0.8 \end{bmatrix}$.
1. Form $\mathbf{I} - \gamma \mathbf{P}^\pi$:

$$
\mathbf{I} - 0.5 \begin{bmatrix} 0.6 & 0.4 \\ 0.2 & 0.8 \end{bmatrix} = \begin{bmatrix} 0.7 & -0.2 \\ -0.1 & 0.6 \end{bmatrix}
$$

2. Determinant: $\det = (0.7)(0.6) - (-0.2)(-0.1) = 0.42 - 0.02 = 0.40$.
3. Inverse:

$$
(\mathbf{I} - \gamma \mathbf{P}^\pi)^{-1} = \frac{1}{0.40} \begin{bmatrix} 0.6 & 0.2 \\ 0.1 & 0.7 \end{bmatrix} = \begin{bmatrix} 1.50 & 0.50 \\ 0.25 & 1.75 \end{bmatrix}
$$

4. Solve $\mathbf{v}^\pi = (\mathbf{I} - \gamma \mathbf{P}^\pi)^{-1} \mathbf{r}^\pi$:

$$
V^\pi(s_1) = 1.50(2) + 0.50(4) = \mathbf{5.0}, \qquad V^\pi(s_2) = 0.25(2) + 1.75(4) = \mathbf{7.5}
$$

   *Verification:* $2 + 0.5(0.6 \cdot 5.0 + 0.4 \cdot 7.5) = 2 + 0.5(6.0) = 5.0$ ✓.

### Numerical 2: Computing $V^\pi(s)$ and $Q^\pi(s, a)$ on a Branching Transition
At state $s$, policy picks $\pi(a_1 \mid s) = 0.4, \pi(a_2 \mid s) = 0.6$, with $\gamma = 0.9$.
- $a_1$: deterministic reward $+2$ leading to $s_1$ ($V^\pi(s_1) = 10$).
- $a_2$: reward $0$, transitioning to $s_1$ w.p. $0.5$ and $s_2$ ($V^\pi(s_2) = -4$) w.p. $0.5$.
1. $Q^\pi(s, a_1) = 2 + 0.9(10) = \mathbf{11.0}$.
2. $Q^\pi(s, a_2) = 0 + 0.9\big(0.5(10) + 0.5(-4)\big) = 0.9(3.0) = \mathbf{2.7}$.
3. $V^\pi(s) = 0.4(11.0) + 0.6(2.7) = 4.40 + 1.62 = \mathbf{6.02}$.

---

### Numerical 3: Optimal Bellman Equation $V^*(s)$ vs. $V^\pi(s)$

In a 1-state self-loop MDP ($s_1$ only), action $a_1$ gives reward $r = 3$ and transitions to $s_1$ with prob $1.0$; action $a_2$ gives reward $r = 5$ and terminates ($p=0$ to $s_1$). With $\gamma = 0.6$, which action is optimal?

**Solution:**
- If always taking $a_1$: $V^{a_1}(s_1) = 3 + 0.6 V^{a_1}(s_1) \implies 0.4 V^{a_1}(s_1) = 3 \implies V^{a_1}(s_1) = \frac{3}{0.4} = \mathbf{7.5}$.
- If taking $a_2$: $V^{a_2}(s_1) = \mathbf{5.0}$.
Thus $V^*(s_1) = \max(7.5, 5.0) = \mathbf{7.5}$, and $\pi^*(s_1) = a_1$.

### Numerical 4: Advantage Function $A^\pi(s, a)$ Verification

Using $V^\pi(s_1) = 5.0$ and $V^\pi(s_2) = 8.0$ from Numerical 1, suppose action $a$ at $s_1$ gives $r = 1.0$ and transitions to $s_1, s_2$ with probs $[0.2, 0.8]$ ($\gamma = 0.5$). Compute $Q^\pi(s_1, a)$ and $A^\pi(s_1, a)$.

**Solution:**

$$
Q^\pi(s_1, a) = 1.0 + 0.5\big(0.2(5.0) + 0.8(8.0)\big) = 1.0 + 0.5(1.0 + 6.4) = 1.0 + 3.7 = \mathbf{4.7}
$$

$$
A^\pi(s_1, a) = Q^\pi(s_1, a) - V^\pi(s_1) = 4.7 - 5.0 = \mathbf{-0.3}
$$

Since $A^\pi(s_1, a) < 0$, action $a$ is worse than the current policy's average at $s_1$.

---

## 7. Common Pitfalls & Summary Checklist
- **Pitfall 1:** Confusing $O(|\mathcal{S}|^3)$ direct matrix inversion (only feasible for $|\mathcal{S}| \le 10^3$) with iterative DP ($O(|\mathcal{S}|^2)$ per sweep).
- **Pitfall 2:** Forgetting that in episodic tasks, shifting all rewards by $+c$ changes optimal policies (positive $+c$ encourages longer episodes; negative $-c$ encourages faster termination!).
- [ ] Can you derive the Bellman Expectation Equation from $G_t = R_{t+1} + \gamma G_{t+1}$?
- [ ] Can you prove why $(\mathbf{I} - \gamma \mathbf{P}^\pi)$ is invertible for $\gamma \in [0, 1)$?
