# Chapter 04 (RL Math Analysis): Bellman Operators, $\gamma$-Contraction, Simulation Lemma, and Performance Difference

> **Books & References:**
> - Dimitri P. Bertsekas, *Dynamic Programming and Optimal Control* (Vol. 1–2) & *Reinforcement Learning and Optimal Control* (2019), Ch. 1–2
> - Agarwal, Jiang, Kakade & Sun (AJKS), *Reinforcement Learning: Theory and Algorithms* (2022), Ch. 1–2
> - Sutton & Barto, *Reinforcement Learning: An Introduction* (2nd Ed., 2018), Ch. 3–4
> **Companion Lab:** [ch04_rl_lemmas_pytorch.py](ch04_rl_lemmas_pytorch.py)

---

## 1. Intuition & Motivation (The Three Pillars of RL Proofs)

Why do iterative RL algorithms converge, how much performance do we lose from tiny approximation errors in $Q$ or the transition model $\hat{P}$, and how do we compare two policies $\pi$ and $\pi'$ without re-simulating every trajectory?

Three foundational lemmas power virtually every theorem in RL theory:
1. **Banach $\gamma$-Contraction (Bertsekas):** Guarantees that repeated application of $\mathcal{T}^\pi$ or $\mathcal{T}^*$ shrinks $L_\infty$ error geometrically by $\gamma$ per step to a **unique** fixed point!
2. **Performance Difference Lemma (Kakade & Langford, 2002; AJKS Lemma 1.16):** Expresses $V^{\pi'}(\mu) - V^\pi(\mu)$ as a telescoping sum of advantages $A^\pi(s, a)$ under $d_\mu^{\pi'}$—the bedrock of **TRPO**, **PPO**, and **NPG convergence**!
3. **Simulation Lemma (Kearns & Singh, 2002; AJKS Lemma 2.2):** Quantifies how transition/reward estimation errors $(\epsilon_P, \epsilon_r)$ compound over horizon $\frac{1}{1-\gamma}$ into value error $\frac{\epsilon_r}{1-\gamma} + \frac{\gamma \epsilon_P}{(1-\gamma)^2}$.

---

## 2. Rigorous Mathematical Formulations & Complete Proofs

### 2.1 Bellman Operators, Monotonicity & $\gamma$-Contraction (Bertsekas)
For any bounded vector $V \in \mathbb{R}^{|\mathcal{S}|}$, define:
$$(\mathcal{T}^\pi V)(s) = \sum_a \pi(a \mid s)\left[r(s, a) + \gamma \sum_{s'} P(s' \mid s, a) V(s')\right]$$
$$(\mathcal{T}^* V)(s) = \max_{a \in \mathcal{A}} \left[r(s, a) + \gamma \sum_{s'} P(s' \mid s, a) V(s')\right]$$

**Proof of $\gamma$-Contraction in $\|\cdot\|_\infty$:**
For any $V_1, V_2 \in \mathbb{R}^{|\mathcal{S}|}$ and any state $s$:
$$\begin{aligned}
\big|(\mathcal{T}^* V_1)(s) - (\mathcal{T}^* V_2)(s)\big|
&= \left|\max_a \left(r(s, a) + \gamma \sum_{s'} P(s'\mid s, a) V_1(s')\right) - \max_a \left(r(s, a) + \gamma \sum_{s'} P(s'\mid s, a) V_2(s')\right)\right| \\
&\le \max_a \gamma \sum_{s'} P(s' \mid s, a) \big|V_1(s') - V_2(s')\big| \quad (\text{since } |\max_a f(a) - \max_a g(a)| \le \max_a |f(a) - g(a)|) \\
&\le \gamma \max_a \left(\sum_{s'} P(s' \mid s, a)\right) \|V_1 - V_2\|_\infty = \gamma \|V_1 - V_2\|_\infty
\end{aligned}$$
Taking $\max_s$ gives $\|\mathcal{T}^* V_1 - \mathcal{T}^* V_2\|_\infty \le \gamma \|V_1 - V_2\|_\infty$. By **Banach's Fixed Point Theorem** (on complete metric space $(\mathbb{R}^{|\mathcal{S}|}, \|\cdot\|_\infty)$), $V_{k+1} = \mathcal{T}^* V_k$ converges to unique $V^*$ with $\|V_k - V^*\|_\infty \le \gamma^k \|V_0 - V^*\|_\infty$! $\qquad \blacksquare$

### 2.2 Greedy Policy Suboptimality Bound (Singh & Yee, 1994)
Suppose $\|\hat{Q} - Q^*\|_\infty \le \epsilon$, and let $\hat{\pi}(s) = \arg\max_a \hat{Q}(s, a)$.
At any state $s$, since $\hat{Q}(s, \hat{\pi}(s)) \ge \hat{Q}(s, \pi^*(s))$:
$$Q^*(s, \pi^*(s)) - Q^*(s, \hat{\pi}(s)) \le \big(\hat{Q}(s, \pi^*(s)) + \epsilon\big) - \big(\hat{Q}(s, \hat{\pi}(s)) - \epsilon\big) \le 2\epsilon$$
Expanding $V^*(s) - V^{\hat{\pi}}(s) = Q^*(s, \pi^*(s)) - r(s, \hat{\pi}(s)) - \gamma P^{\hat{\pi}} V^{\hat{\pi}}(s) = \big[Q^*(s, \pi^*(s)) - Q^*(s, \hat{\pi}(s))\big] + \gamma \big(P^{\hat{\pi}}(V^* - V^{\hat{\pi}})\big)(s)$:
$$\|V^* - V^{\hat{\pi}}\|_\infty \le 2\epsilon + \gamma \|V^* - V^{\hat{\pi}}\|_\infty \implies \|V^* - V^{\hat{\pi}}\|_\infty \le \frac{2\epsilon}{1 - \gamma}$$
*(More tightly, if $\|\hat{V} - V^*\|_\infty \le \epsilon_V$, then $\|\hat{Q} - Q^*\|_\infty \le \gamma \epsilon_V$, giving $\frac{2\gamma \epsilon_V}{1 - \gamma}$!)*

### 2.3 Complete Proof of the Performance Difference Lemma (AJKS Lemma 1.16)
Let $d_\mu^\pi(s) = (1 - \gamma)\sum_{t=0}^\infty \gamma^t P^\pi(s_t = s \mid s_0 \sim \mu)$. For *any* two policies $\pi, \pi'$:
$$\begin{aligned}
V^{\pi'}(\mu) - V^\pi(\mu)
&= \mathbb{E}_{\tau \sim \pi', s_0 \sim \mu}\left[\sum_{t=0}^\infty \gamma^t r(s_t, a_t) - V^\pi(s_0)\right] \\
&= \mathbb{E}_{\tau \sim \pi'}\left[\sum_{t=0}^\infty \gamma^t \Big(r(s_t, a_t) + \gamma V^\pi(s_{t+1}) - V^\pi(s_t)\Big)\right] \quad \Big(\text{since } \sum_{t=0}^\infty \gamma^{t+1} V^\pi(s_{t+1}) - \sum_{t=0}^\infty \gamma^t V^\pi(s_t) = -V^\pi(s_0)\Big) \\
&= \mathbb{E}_{\tau \sim \pi'}\left[\sum_{t=0}^\infty \gamma^t \Big(\mathbb{E}[r(s_t, a_t) + \gamma V^\pi(s_{t+1}) \mid s_t, a_t] - V^\pi(s_t)\Big)\right] \\
&= \mathbb{E}_{\tau \sim \pi'}\left[\sum_{t=0}^\infty \gamma^t A^\pi(s_t, a_t)\right] = \frac{1}{1 - \gamma} \mathbb{E}_{s \sim d_\mu^{\pi'},\, a \sim \pi'(\cdot \mid s)}\big[A^\pi(s, a)\big] \qquad \blacksquare
\end{aligned}$$

### 2.4 Proof Sketch of the Simulation Lemma
For two MDPs $M = (P, r)$ and $\hat{M} = (\hat{P}, \hat{r})$ with rewards in $[0, 1]$ ($V^\pi \in [0, \frac{1}{1-\gamma}]$), $|\hat{r} - r| \le \epsilon_r$, $\|\hat{P} - P\|_1 \le \epsilon_P$:
$$V_M^\pi(s) - V_{\hat{M}}^\pi(s) = \big(r^\pi(s) - \hat{r}^\pi(s)\big) + \gamma \big(P^\pi - \hat{P}^\pi\big) V_M^\pi(s) + \gamma \hat{P}^\pi \big(V_M^\pi - V_{\hat{M}}^\pi\big)(s)$$
Bound the second term via **Hölder's inequality**: $|(P^\pi - \hat{P}^\pi) V_M^\pi| \le \|P^\pi - \hat{P}^\pi\|_1 \|V_M^\pi\|_\infty \le \frac{\epsilon_P}{1-\gamma}$. Taking $\|\cdot\|_\infty$ and rearranging $(1 - \gamma)\|V_M^\pi - V_{\hat{M}}^\pi\|_\infty$:
$$\|V_M^\pi - V_{\hat{M}}^\pi\|_\infty \le \frac{\epsilon_r}{1 - \gamma} + \frac{\gamma \epsilon_P}{(1 - \gamma)^2}$$

---

## 3. Worked Numericals

### Numerical 1: Value Iteration Stopping Criterion
Suppose $\gamma = 0.9$ and rewards are in $[0, 1]$, so $\|V_0 - V^*\|_\infty \le \frac{1}{1-\gamma} = 10$. How many iterations $k$ of Value Iteration guarantee $\|V_k - V^*\|_\infty \le 0.01$?

**Solution:**
Require $10 \times (0.9)^k \le 0.01 \iff (0.9)^k \le 10^{-3} \implies k \ge \frac{\ln(1000)}{-\ln(0.9)} \approx \frac{6.9078}{0.10536} \approx 65.56 \implies \mathbf{k = 66}$ iterations!

### Numerical 2: Simulation Lemma Horizon Amplification
With $\gamma = 0.95$, $\epsilon_r = 0.01$, $\epsilon_P = 0.01$:
$$\|V_M^\pi - V_{\hat{M}}^\pi\|_\infty \le \frac{0.01}{0.05} + \frac{0.95 \times 0.01}{0.0025} = 0.20 + 3.80 = \mathbf{4.00}$$

---

## 4. Common Pitfalls & Summary Checklist

- **Pitfall 1 — Contraction Fails with Function Approximation:** Projected Bellman operators $\Pi \mathcal{T}^\pi$ (on-policy) are $\gamma$-contractions in the $d^\pi$-weighted $L_2$ norm, **not** $L_\infty$; off-policy $\Pi \mathcal{T}^*$ can fail to contract completely (Deadly Triad!).
- **Checklist:** [ ] Prove $\gamma$-contraction of $\mathcal{T}^*$; [ ] Prove the Performance Difference Lemma; [ ] Run [ch04_rl_lemmas_pytorch.py](ch04_rl_lemmas_pytorch.py).
