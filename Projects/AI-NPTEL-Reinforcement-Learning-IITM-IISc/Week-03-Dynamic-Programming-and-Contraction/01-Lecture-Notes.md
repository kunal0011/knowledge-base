# Week 03: Dynamic Programming, Bellman Operators & Contraction Mappings

> **Navigation:** [← Week 02](../Week-02-MDPs-and-Value-Functions/01-Lecture-Notes.md) | [Course Home](../README.md) | [Week 03 Quiz & Solutions](./02-Weekly-Quiz-and-Solutions.md) | [PyTorch Lab](./week03_dp_pytorch.py)

---

## 1. Intuition & Motivation

In Week 2, we saw that the Bellman Optimality Equation for $V^*$ is **non-linear** ($\max_a$), so we cannot solve it with $(\mathbf{I} - \gamma \mathbf{P})^{-1}$. How do we compute $V^*$ and $\pi^*$ when we know the MDP model $(\mathcal{P}, \mathcal{R})$?
**Dynamic Programming (DP)** turns the Bellman equations into **iterative update rules**. Remarkably, starting from *any* arbitrary initial guess $V_0$ (even all zeros or random garbage), repeatedly applying the Bellman operator is guaranteed to converge to the **unique** $V^*$!

---

## 2. Key Idea & Geometric Interpretation

Think of the space of all value functions $\mathbb{R}^{|\mathcal{S}|}$ as a metric space equipped with the **Supremum ($L_\infty$) Distance**:

$$
\|U - V\|_\infty \triangleq \max_{s \in \mathcal{S}} |U(s) - V(s)|
$$

Applying the Bellman operator $\mathcal{T}^*$ acts like a **photocopier set to $\gamma$ zoom (e.g., 90%)**: no matter how far apart two vectors $U$ and $V$ start, after one application of $\mathcal{T}^*$, their worst-case distance shrinks by at least a factor of $\gamma < 1$. Repeating this infinitely collapses *every* starting point to a single fixed point $V^*$.

---

## 3. Rigorous Mathematical Formulation & Proofs (IISc Standard)

### 3.1 Bellman Operators
Define $\mathcal{T}^\pi, \mathcal{T}^* : \mathbb{R}^{|\mathcal{S}|} \to \mathbb{R}^{|\mathcal{S}|}$:

$$
(\mathcal{T}^\pi V)(s) = \sum_{a \in \mathcal{A}} \pi(a \mid s)\Big[\mathcal{R}(s,a) + \gamma \sum_{s' \in \mathcal{S}} \mathcal{P}(s' \mid s,a) V(s')\Big]
$$

$$
(\mathcal{T}^* V)(s) = \max_{a \in \mathcal{A}} \Big[\mathcal{R}(s,a) + \gamma \sum_{s' \in \mathcal{S}} \mathcal{P}(s' \mid s,a) V(s')\Big]
$$

### 3.2 Proof: $\mathcal{T}^*$ is a $\gamma$-Contraction in $L_\infty$ Norm
Let $U, V \in \mathbb{R}^{|\mathcal{S}|}$ be arbitrary. Using the elementary inequality $\big|\max_a f(a) - \max_a g(a)\big| \le \max_a |f(a) - g(a)|$:

$$
\begin{aligned}
|(\mathcal{T}^* U)(s) - (\mathcal{T}^* V)(s)|
&\le \max_{a \in \mathcal{A}} \left| \gamma \sum_{s' \in \mathcal{S}} \mathcal{P}(s' \mid s,a) \big(U(s') - V(s')\big) \right| \\
&\le \gamma \max_{a \in \mathcal{A}} \sum_{s' \in \mathcal{S}} \mathcal{P}(s' \mid s,a)\, |U(s') - V(s')| \\
&\le \gamma \max_{a \in \mathcal{A}} \sum_{s' \in \mathcal{S}} \mathcal{P}(s' \mid s,a)\, \|U - V\|_\infty = \gamma \|U - V\|_\infty
\end{aligned}
$$

Taking $\max_{s \in \mathcal{S}}$ on the LHS:

$$
\|\mathcal{T}^* U - \mathcal{T}^* V\|_\infty \le \gamma \|U - V\|_\infty \quad \blacksquare
$$

By the **Banach Fixed-Point Theorem** (since $(\mathbb{R}^{|\mathcal{S}|}, \|\cdot\|_\infty)$ is a complete metric space and $\gamma \in [0, 1)$):
1. $\mathcal{T}^*$ has a **unique fixed point** $V^*$ satisfying $\mathcal{T}^* V^* = V^*$.
2. For any $V_0$, $V_{k+1} = \mathcal{T}^* V_k$ converges to $V^*$ at linear rate $\|V_k - V^*\|_\infty \le \gamma^k \|V_0 - V^*\|_\infty$.
3. **A Posteriori Stopping Bound:** $\|V_k - V^*\|_\infty \le \frac{1}{1 - \gamma} \|V_{k+1} - V_k\|_\infty$.

---

## 4. Policy Iteration vs. Value Iteration

| Algorithm | Mechanism | Convergence | Practical Tradeoff |
|:---|:---|:---|:---|
| **Policy Iteration (PI)** | Alternates full **Policy Evaluation** ($V^\pi$) and **Policy Improvement** ($\pi'(s) = \arg\max_a Q^\pi(s, a)$) | Finite steps (since $|\mathcal{A}|^{|\mathcal{S}|}$ policies are finite & improvement is strict) | Fewer outer iterations, expensive evaluation |
| **Value Iteration (VI)** | Applies $V_{k+1} = \mathcal{T}^* V_k$ directly (1-step evaluation + max) | Linear $\gamma^k$ | Cheap per sweep, extracts $\pi^*$ at end |
| **Generalized Policy Iteration (GPI)** | Any interleaving of partial evaluation + improvement | Converges when both stabilize | Foundation of Actor-Critic, SARSA, PPO! |

### Policy Improvement Theorem (Proof Sketch)
If $\pi'(s)$ satisfies $Q^\pi(s, \pi'(s)) \ge V^\pi(s)$ for all $s$:

$$
V^\pi(s) \le Q^\pi(s, \pi'(s)) = \mathbb{E}_{\pi'}[R_{t+1} + \gamma V^\pi(S_{t+1}) \mid S_t = s] \le \mathbb{E}_{\pi'}[R_{t+1} + \gamma R_{t+2} + \gamma^2 V^\pi(S_{t+2}) \mid S_t = s] \le \dots \le V^{\pi'}(s)
$$

---

## 5. Worked Numericals (Step-by-Step)

### Numerical 1: Synchronous vs. Gauss–Seidel (In-Place) Value Iteration
2-state MDP ($\gamma = 0.5$), actions $\{a_1, a_2\}$:
- State $s_1$: $a_1 \to (r=2, s_1\text{ w.p. }1)$; $a_2 \to (r=4, s_2\text{ w.p. }1)$.
- State $s_2$: $a_1 \to (r=1, s_2\text{ w.p. }1)$; $a_2 \to (r=0, s_1\text{ w.p. }1)$.
Start with $V_0 = [0, 0]^T$:
- **Synchronous Iteration 1:** $V_1(s_1) = \max(2, 4) = \mathbf{4.0}$, $V_1(s_2) = \max(1, 0) = \mathbf{1.0}$.
- **Synchronous Iteration 2:**
  - $V_2(s_1) = \max(2 + 0.5(4.0),\ 4 + 0.5(1.0)) = \max(4.0, 4.5) = \mathbf{4.5}$.
  - $V_2(s_2) = \max(1 + 0.5(1.0),\ 0 + 0.5(4.0)) = \max(1.5, 2.0) = \mathbf{2.0}$.
- **Gauss–Seidel (In-Place) Sweep 1 ($s_1$ then $s_2$):**
  - Update $s_1$ first: $V(s_1) \leftarrow \mathbf{4.0}$.
  - Immediately use $V(s_1) = 4.0$ to update $s_2$: $V(s_2) \leftarrow \max(1 + 0.5(0),\ 0 + 0.5(4.0)) = \mathbf{2.0}$ *(already reaches $2.0$ in 1 sweep instead of 2!)*.

---

### Numerical 2: Policy Iteration (Evaluation + Greedy Improvement)

In a 2-state MDP ($\gamma = 0.5$), policy $\pi_0$ gives $V^{\pi_0}(s_1) = 2.0, V^{\pi_0}(s_2) = 4.0$. At state $s_1$, action $a_1$ (current) gives $r = 1.0$, transitions $[1.0, 0.0]$; action $a_2$ gives $r = 1.5$, transitions $[0.0, 1.0]$. Perform one Policy Improvement step at $s_1$.

**Solution:**
- $Q^{\pi_0}(s_1, a_1) = 1.0 + 0.5(2.0) = 2.0 = V^{\pi_0}(s_1)$.
- $Q^{\pi_0}(s_1, a_2) = 1.5 + 0.5(4.0) = 3.5 > 2.0$.
Greedy improvement switches $\pi_1(s_1) = a_2$, strictly increasing $V^{\pi_1}(s_1) \ge 3.5$!

### Numerical 3: Contraction Error Bound for Asynchronous VI

Suppose $\|V_k - V_{k-1}\|_\infty = 0.25$ and $\gamma = 0.8$. What is the guaranteed bound on $\|V_k - V^*\|_\infty$?

**Solution:**
By the standard Bellman residual bound $\|V_k - V^*\|_\infty \le \frac{\gamma}{1 - \gamma}\|V_k - V_{k-1}\|_\infty$:

$$
\|V_k - V^*\|_\infty \le \frac{0.8}{1 - 0.8}(0.25) = 4.0 \times 0.25 = \mathbf{1.0}
$$

---

## 6. Pitfalls & Summary Checklist
- **Pitfall:** Thinking DP works without a model. DP requires **exact $\mathcal{P}(s'\mid s,a)$ and $\mathcal{R}(s,a)$** (Model-Free MC/TD in Weeks 4–5 remove this requirement).
- [ ] Can you prove $\mathcal{T}^*$ is a $\gamma$-contraction in $\|\cdot\|_\infty$?
- [ ] Can you state the difference between Synchronous VI and Gauss–Seidel In-Place VI?
