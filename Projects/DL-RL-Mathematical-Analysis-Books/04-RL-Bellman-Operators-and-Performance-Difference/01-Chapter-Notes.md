# Chapter 04 (RL Math Analysis): Bellman Operators, $\gamma$-Contraction, Simulation Lemma, and Performance Difference

> **Books:** Dimitri P. Bertsekas (*Dynamic Programming and Optimal Control*, Ch. 1–2) & Agarwal, Jiang, Kakade, Sun (*RL: Theory & Algorithms*, Ch. 1–2)  
> **Companion Lab:** [ch04_rl_lemmas_pytorch.py](ch04_rl_lemmas_pytorch.py)

---

## 1. Key Intuition (The Three Fundamental Lemmas of RL Theory)

All theoretical RL algorithms—Value Iteration, Fitted Q-Iteration, Model-Based RL, and TRPO/PPO—rest on three foundational mathematical lemmas:
1. **Banach Contraction of Bellman Operators ($\mathcal{T}^\pi$ and $\mathcal{T}^*$):** Guarantees that Value Iteration converges geometrically at rate $\gamma^k$ to a *unique* fixed point $V^*$ regardless of initialization!
2. **Performance Difference Lemma (Kakade & Langford, 2002):** Expresses the exact gap $V^{\pi'}(\mu) - V^\pi(\mu)$ in terms of the advantage $A^\pi(s, a)$ under the *new* policy's state distribution $d^{\pi'}$.
3. **Simulation Lemma (Kearns & Singh, 2002):** Bounds how much value functions can differ between a true MDP $M$ and an estimated model $\hat{M}$ with $\|\hat{P} - P\|_1 \le \epsilon_P$ and $|\hat{r} - r| \le \epsilon_r$.

---

## 2. Rigorous Mathematical Formulations & Derivations

### 2.1 $\gamma$-Contraction & Bellman Error Bound (Bertsekas)
For bounded value functions $V_1, V_2 \in \mathbb{R}^{|\mathcal{S}|}$, define the Bellman Optimality Operator $(\mathcal{T}^* V)(s) = \max_a \big[r(s, a) + \gamma \sum_{s'} P(s' \mid s, a) V(s')\big]$.
$$|(\mathcal{T}^* V_1)(s) - (\mathcal{T}^* V_2)(s)| \le \max_a \gamma \sum_{s'} P(s' \mid s, a)|V_1(s') - V_2(s')| \le \gamma \|V_1 - V_2\|_\infty$$
Hence $\|\mathcal{T}^* V_1 - \mathcal{T}^* V_2\|_\infty \le \gamma \|V_1 - V_2\|_\infty$. By Banach's Fixed Point Theorem, $V_{k+1} = \mathcal{T}^* V_k$ converges to unique $V^*$: $\|V_k - V^*\|_\infty \le \gamma^k \|V_0 - V^*\|_\infty$.

**Greedy Policy Suboptimality Bound (Singh & Yee, 1994):**
If $\|\hat{Q} - Q^*\|_\infty \le \epsilon$, how suboptimal is the greedy policy $\hat{\pi}(s) = \arg\max_a \hat{Q}(s, a)$?
$$\|V^* - V^{\hat{\pi}}\|_\infty \le \frac{2\gamma \epsilon}{1 - \gamma}$$
*(Wait: for $\hat{V}$ with $\|\mathcal{T}^* V - V\|_\infty \le \delta$, $\|V^* - V^{\pi_V}\|_\infty \le \frac{2\gamma \delta}{(1-\gamma)^2}$ or $\frac{2}{1-\gamma}\|V - V^*\|_\infty$!)*

### 2.2 Proof of the Performance Difference Lemma (AJKS Lemma 1.16)
Define the discounted state occupancy measure $d_\mu^\pi(s) = (1 - \gamma)\sum_{t=0}^\infty \gamma^t P^\pi(s_t = s \mid s_0 \sim \mu)$.
**Theorem:** For any two policies $\pi, \pi'$ and initial distribution $\mu$:
$$V^{\pi'}(\mu) - V^\pi(\mu) = \frac{1}{1 - \gamma} \mathbb{E}_{s \sim d_\mu^{\pi'},\, a \sim \pi'(\cdot \mid s)}\big[A^\pi(s, a)\big]$$
**Proof:**
$$\begin{aligned}
V^{\pi'}(\mu) - V^\pi(\mu)
&= \mathbb{E}_{\tau \sim \pi', s_0 \sim \mu}\left[\sum_{t=0}^\infty \gamma^t r(s_t, a_t)\right] - \mathbb{E}_{s_0 \sim \mu}\big[V^\pi(s_0)\big] \\
&= \mathbb{E}_{\tau \sim \pi'}\left[\sum_{t=0}^\infty \gamma^t \Big(r(s_t, a_t) + \gamma V^\pi(s_{t+1}) - V^\pi(s_t)\Big)\right] \quad \text{(telescoping sum!)} \\
&= \mathbb{E}_{\tau \sim \pi'}\left[\sum_{t=0}^\infty \gamma^t \Big(Q^\pi(s_t, a_t) - V^\pi(s_t)\Big)\right] = \frac{1}{1-\gamma} \mathbb{E}_{s \sim d_\mu^{\pi'}, a \sim \pi'}\big[A^\pi(s, a)\big] \qquad \blacksquare
\end{aligned}$$

### 2.3 Simulation Lemma (Model-Based RL Error Bound)
Suppose $\hat{M}$ and $M$ have rewards in $[0, 1]$ with $|\hat{r}(s, a) - r(s, a)| \le \epsilon_r$ and $\|\hat{P}(\cdot \mid s, a) - P(\cdot \mid s, a)\|_1 \le \epsilon_P$ for all $(s, a)$. Then for *every* policy $\pi$:
$$\|V_M^\pi - V_{\hat{M}}^\pi\|_\infty \le \frac{\epsilon_r}{1 - \gamma} + \frac{\gamma \epsilon_P}{(1 - \gamma)^2}$$
*(Notice the $\frac{1}{(1-\gamma)^2}$ horizon dependence from compounding transition errors!)*

---

## 3. Worked Numericals

### Numerical 1: Greedy Suboptimality from Approximate Q-Values
Suppose $\gamma = 0.9$ and an approximate Q-function satisfies $\|\hat{Q} - Q^*\|_\infty \le 0.05$. What is the worst-case suboptimality $\|V^* - V^{\hat{\pi}}\|_\infty$ of the greedy policy $\hat{\pi}$?

**Solution:**
$$\|V^* - V^{\hat{\pi}}\|_\infty \le \frac{2\gamma \epsilon}{1 - \gamma} = \frac{2(0.9)(0.05)}{1 - 0.9} = \frac{0.09}{0.10} = \mathbf{0.90}$$

---

## 4. Checklist
- [ ] Prove the Performance Difference Lemma via the telescoping sum $\sum \gamma^t (V^\pi(s_t) - \gamma V^\pi(s_{t+1})) = V^\pi(s_0)$.
- [ ] Apply the Greedy Suboptimality and Simulation Lemma bounds.
- [ ] Run [ch04_rl_lemmas_pytorch.py](ch04_rl_lemmas_pytorch.py) to verify the Performance Difference Lemma numerically on an MDP.
