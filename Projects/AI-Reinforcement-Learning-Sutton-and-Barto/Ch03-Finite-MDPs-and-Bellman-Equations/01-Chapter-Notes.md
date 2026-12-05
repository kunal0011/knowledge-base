# Chapter 3: Finite MDPs & The Bellman Equations

> **Reference:** Sutton & Barto, *RL*, Ch. 3  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch03_mdp_bellman.py](ch03_mdp_bellman.py)

---

## 3.1 Agent–Environment Loop, Returns & Value Functions

- **Markov Property:** $p(s', r \mid s, a)$ depends **only** on current $(s, a)$.
- **Discounted Return:** $G_t = R_{t+1} + \gamma R_{t+2} + \gamma^2 R_{t+3} + \dots = R_{t+1} + \gamma G_{t+1}$ ($\gamma \in [0, 1)$).
- **State-Value $v_\pi(s)$:** Expected return starting in $s$ and following policy $\pi$: $v_\pi(s) = \mathbb{E}_\pi[G_t \mid S_t = s]$.
- **Action-Value $q_\pi(s, a)$:** Expected return starting in $s$, taking action $a$, then following $\pi$.

---

## 3.2 Bellman Expectation & Bellman Optimality Equations

1. **Bellman Expectation Equation for $v_\pi$:**

$$
v_\pi(s) = \sum_a \pi(a \mid s) \sum_{s', r} p(s', r \mid s, a) \big[ r + \gamma v_\pi(s') \big]
$$

   In matrix form (linear system!): $v_\pi = r_\pi + \gamma P_\pi v_\pi \implies v_\pi = (I - \gamma P_\pi)^{-1} r_\pi$.
2. **Bellman Optimality Equations ($v_*, q_*$):** Replace $\sum_a \pi(a \mid s)$ with $\max_a$ (now **nonlinear**!):

$$
v_*(s) = \max_a \sum_{s', r} p(s', r \mid s, a) \big[ r + \gamma v_*(s') \big], \qquad q_*(s, a) = \sum_{s', r} p(s', r \mid s, a) \big[ r + \gamma \max_{a'} q_*(s', a') \big]
$$

---

## 3.3 Step-by-Step "Trivial" Details Explained

- **Why is $(I - \gamma P_\pi)$ ALWAYS invertible when $\gamma \in [0, 1)$?**
  Since $P_\pi$ is a stochastic matrix (rows sum to $1$), every eigenvalue $\lambda$ of $P_\pi$ satisfies $|\lambda| \le 1$. Therefore every eigenvalue of $I - \gamma P_\pi$ is $1 - \gamma \lambda \neq 0$ (since $|\gamma \lambda| \le \gamma < 1$), so $0$ is never an eigenvalue!
