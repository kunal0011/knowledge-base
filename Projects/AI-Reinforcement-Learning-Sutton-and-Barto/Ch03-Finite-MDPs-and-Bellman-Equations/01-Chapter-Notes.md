# Chapter 3: Finite MDPs & The Bellman Equations

| Field | Details |
| :--- | :--- |
| **Module** | [Sutton & Barto RL Index](../README.md) |
| **Book Chapters** | Ch. 3 (Finite Markov Decision Processes) |
| **Prerequisites** | [Ch 1–2 Bandits](../Ch01-02-Bandits-and-Exploration/01-Chapter-Notes.md), [Linear Algebra](../../AI-Linear-Algebra-Gilbert-Strang/README.md) |
| **Companion Lab** | [ch03_mdp_bellman.py](ch03_mdp_bellman.py) |
| **Solved Numericals** | [02-Solved-Numericals.md](02-Solved-Numericals.md) |
| **Key Concepts** | Markov property, Return $G_t$, Value functions $v_\pi, q_\pi$, Bellman Expectation & Optimality Equations |

---

## 1. Chapter Overview & Visual Architecture

Chapter 3 generalizes single-state bandits to **sequential decision making** under uncertainty via Finite Markov Decision Processes (MDPs). Actions now influence both immediate rewards and future states, and the Bellman equations express recursive consistency conditions that underpin Dynamic Programming, TD learning, and Policy Gradients.

```mermaid
flowchart LR
    S["State S_t"] --> P["Policy pi(a given s)"]
    P --> A["Action A_t"]
    A --> E["Environment Dynamics p(s', r given s, a)"]
    E --> R["Reward R_{t+1}"]
    E --> S2["Next State S_{t+1}"]
    S2 --> S
```

---

## 2. Beginner Intuition ("Why This Exists")

In bandits, every action was independent of the next. In real sequential tasks (games, robotics, dialogue), taking a bad action today can trap you in a bad state tomorrow, while sacrificing reward now can unlock huge rewards later.

To evaluate a state or action, we need the **expected cumulative future reward** (value function). Instead of unrolling infinitely many future trajectories, the **Bellman equations** observe a simple recursive truth: *the value of where you are equals the immediate reward plus the discounted value of where you land next.*

---

## 3. Core Mathematics & Derivations

### 3.1 Agent–Environment Loop, Returns & Value Functions

- **Markov Property:** The transition dynamics $p(s', r \mid s, a) = \Pr\{S_t = s', R_t = r \mid S_{t-1} = s, A_{t-1} = a\}$ depend **only** on the current state-action pair $(s, a)$, not on earlier history.
- **Discounted Return ($\gamma \in [0, 1)$):**

$$
G_t = R_{t+1} + \gamma R_{t+2} + \gamma^2 R_{t+3} + \dots = \sum_{k=0}^\infty \gamma^k R_{t+k+1} = R_{t+1} + \gamma G_{t+1}
$$

- **State-Value Function $v_\pi(s)$:** Expected return starting in $s$ and following policy $\pi$:

$$
v_\pi(s) = \mathbb{E}_\pi[G_t \mid S_t = s]
$$

- **Action-Value Function $q_\pi(s, a)$:** Expected return starting in $s$, taking action $a$, and then following $\pi$:

$$
q_\pi(s, a) = \mathbb{E}_\pi[G_t \mid S_t = s, A_t = a]
$$

### 3.2 Bellman Expectation & Bellman Optimality Equations

1. **Bellman Expectation Equation for $v_\pi$:**

$$
v_\pi(s) = \sum_a \pi(a \mid s) \sum_{s', r} p(s', r \mid s, a) \big[ r + \gamma v_\pi(s') \big]
$$

For a finite state space $\mathcal{S}$ with $|\mathcal{S}| = N$, let $\mathbf{v}_\pi \in \mathbb{R}^N$ be the state-value vector, $\mathbf{r}_\pi \in \mathbb{R}^N$ the expected immediate reward vector under $\pi$, and $\mathbf{P}_\pi \in \mathbb{R}^{N \times N}$ the state-transition matrix where $[\mathbf{P}_\pi]_{s, s'} = \sum_a \pi(a \mid s) \sum_r p(s', r \mid s, a)$. This yields a **linear system**:

$$
\mathbf{v}_\pi = \mathbf{r}_\pi + \gamma \mathbf{P}_\pi \mathbf{v}_\pi \implies \mathbf{v}_\pi = (\mathbf{I} - \gamma \mathbf{P}_\pi)^{-1} \mathbf{r}_\pi
$$

2. **Bellman Optimality Equations ($v_*, q_*$):** Replace $\sum_a \pi(a \mid s)$ with $\max_a$ (now **nonlinear**):

$$
v_*(s) = \max_a \sum_{s', r} p(s', r \mid s, a) \big[ r + \gamma v_*(s') \big]
$$

$$
q_*(s, a) = \sum_{s', r} p(s', r \mid s, a) \big[ r + \gamma \max_{a'} q_*(s', a') \big]
$$

### 3.3 Step-by-Step "Trivial" Details Explained

**Why is $(\mathbf{I} - \gamma \mathbf{P}_\pi)$ ALWAYS invertible when $\gamma \in [0, 1)$?**

Since $\mathbf{P}_\pi \in \mathbb{R}^{N \times N}$ is a row-stochastic matrix (all entries $\ge 0$ and rows sum to $1$), by Gershgorin's Circle Theorem every eigenvalue $\lambda$ of $\mathbf{P}_\pi$ satisfies $|\lambda| \le 1$. Therefore every eigenvalue of $\mathbf{I} - \gamma \mathbf{P}_\pi$ is $1 - \gamma \lambda \neq 0$ (since $|\gamma \lambda| \le \gamma < 1$), so $0$ is never an eigenvalue and $(\mathbf{I} - \gamma \mathbf{P}_\pi)$ is guaranteed invertible!

---

## 4. Algorithms, Failure Modes & Edge Cases

### Exact Policy Evaluation via Linear Solve
For small finite MDPs ($N \lesssim 10^3$), construct $\mathbf{P}_\pi \in \mathbb{R}^{N \times N}$ and $\mathbf{r}_\pi \in \mathbb{R}^N$ and solve $(\mathbf{I} - \gamma \mathbf{P}_\pi)\mathbf{v}_\pi = \mathbf{r}_\pi$ directly ($O(N^3)$ time).

### Failure Modes & Edge Cases
- **Undiscounted Continuing Tasks ($\gamma = 1$):** If a task never terminates and $\gamma = 1$, $G_t$ can diverge to $\pm\infty$ and $(\mathbf{I} - \mathbf{P}_\pi)$ is singular (since $\mathbf{P}_\pi \mathbf{1} = \mathbf{1}$ gives eigenvalue $0$). Only use $\gamma = 1$ for **episodic** tasks guaranteed to reach a terminal absorbing state.
- **Matrix Inversion Scaling ($O(|\mathcal{S}|^3)$):** Direct inversion is intractable for large state spaces (e.g., Atari, Go), motivating iterative Dynamic Programming (Ch. 4) and sample-based TD/MC methods (Ch. 5–6).
- **Non-Markovian Observations:** If hidden state variables affect transitions or rewards, $p(s', r \mid s, a)$ is no longer well-defined; frame stacking or recurrent state representations are required.

---

## 5. Lab & Companion Walkthrough

- **Python Lab ([ch03_mdp_bellman.py](ch03_mdp_bellman.py)):** Forms $\mathbf{I} - \gamma \mathbf{P}_\pi \in \mathbb{R}^{2 \times 2}$ and solves for $\mathbf{v}_\pi = [3.2, 5.6]^\top$ via `np.linalg.solve`.
- **Solved Numericals ([02-Solved-Numericals.md](02-Solved-Numericals.md)):** Derives the same 2-state MDP linear system by hand and solves it step by step.

---

## 6. Summary, Key Takeaways & Navigation

- **Returns $G_t$** unroll recursively as $R_{t+1} + \gamma G_{t+1}$, turning infinite-horizon objectives into tractable Bellman equations.
- **Bellman Expectation** for fixed $\pi$ is a **linear system** $\mathbf{v}_\pi = (\mathbf{I} - \gamma \mathbf{P}_\pi)^{-1} \mathbf{r}_\pi$, always uniquely solvable for $\gamma \in [0, 1)$.
- **Bellman Optimality** introduces $\max_a$, making the system nonlinear and requiring iterative or sample-based solvers.

← [Previous: Ch 1–2 Bandits](../Ch01-02-Bandits-and-Exploration/01-Chapter-Notes.md) | [Module Index](../README.md) | [Next: Ch 4 Dynamic Programming](../Ch04-Dynamic-Programming/01-Chapter-Notes.md) →
