# Chapter 05 (RL Math Analysis): Sample Complexity (Generative Model) and Regret Bounds (UCBVI)

> **Books & References:**
> - Agarwal, Jiang, Kakade & Sun (AJKS), *Reinforcement Learning: Theory and Algorithms* (2022), Ch. 2 (Generative Model) & Ch. 7 (Strategic Exploration / UCBVI)
> - Azar, Munos & Kappen (2013), *Minimax PAC Bounds on the Sample Complexity of RL*
> - Azar, Osband & Munos (2017), *Minimax Regret Bounds for Reinforcement Learning (UCBVI)*
> **Companion Lab:** [ch05_sample_complexity_pytorch.py](ch05_sample_complexity_pytorch.py)

---

## 1. Intuition & Motivation (The Price of Unknown Transitions & Exploration)

In supervised learning, estimating a mean to accuracy $\epsilon$ needs $O(1/\epsilon^2)$ samples. In Reinforcement Learning with $S$ states, $A$ actions, and horizon $H = \frac{1}{1-\gamma}$, two deeper statistical questions arise:
1. **Simulator / Generative Model (AJKS Ch. 2):** If we can query *any* $(s, a)$ pair $N$ times to build an empirical MDP $\hat{M}$, how many total queries $S A N$ guarantee $\|V^* - V^{\hat{\pi}^*}\|_\infty \le \epsilon$?
2. **Online Exploration (AJKS Ch. 7):** Without a simulator, an agent starting at $s_1$ might never discover high-reward states hidden behind $H$ steps unless it explores strategically! Random $\epsilon$-greedy exploration can take **exponential $\Omega(A^H)$** episodes on a combination-lock MDP, whereas **Optimism in the Face of Uncertainty (UCBVI)** achieves **polynomial $\tilde{O}(\sqrt{H^3 S A K})$** regret!

```mermaid
flowchart LR
    Naive["Naive Simulation Lemma + L1 Bound: O(S^2 A / ((1-g)^4 eps^2))"] -->|"Avoid L1 union bound via Hoeffding on V*"| Mid["O(SA / ((1-g)^4 eps^2))"]
    Mid -->|"Variance-aware Bernstein + Absorbing MDP"| Opt["Minimax Optimal: O(SA / ((1-g)^3 eps^2))"]
```

---

## 2. Rigorous Mathematical Formulations & Derivations

### 2.1 Why Naive Hoeffding Gives $\frac{S A}{(1-\gamma)^4 \epsilon^2}$ vs. Minimax $\frac{S A}{(1-\gamma)^3 \epsilon^2}$
Suppose we draw $N$ samples from $P(\cdot \mid s, a)$ for every $(s, a)$ pair and solve $\hat{M}$ exactly ($\hat{V}^*, \hat{\pi}^*$).
1. **Naive $L_1$ Simulation Lemma:** By Weissman's inequality, $\|\hat{P}(\cdot \mid s, a) - P(\cdot \mid s, a)\|_1 \le \sqrt{\frac{2 S \ln(2SA/\delta)}{N}}$. Plugging $\epsilon_P$ into the Simulation Lemma $\frac{\gamma \epsilon_P}{(1-\gamma)^2} \le \epsilon$ requires $N = \tilde{O}\big(\frac{S}{(1-\gamma)^4 \epsilon^2}\big)$, giving **$O\big(\frac{S^2 A}{(1-\gamma)^4 \epsilon^2}\big)$** total samples (an extra $S$!).
2. **Eliminating the Extra $S$:** Instead of bounding $\|\hat{P} - P\|_1$, we only need $|(\hat{P} - P) V^*|$ to be small! For a *fixed* $V^*$ with $\|V^*\|_\infty \le \frac{1}{1-\gamma}$, Hoeffding gives $\frac{1}{1-\gamma}\sqrt{\frac{\ln(2SA/\delta)}{2N}}$, yielding $\tilde{O}\big(\frac{SA}{(1-\gamma)^4 \epsilon^2}\big)$ total samples.
3. **Eliminating the Extra $\frac{1}{1-\gamma}$ (Azar et al., 2013; Agarwal et al., 2020):**
   - **Variance Bellman Equation (Law of Total Variance):** The sum of per-step transition variances along a trajectory is bounded by $\frac{1}{(1-\gamma)^2}$, **NOT** $\frac{1}{(1-\gamma)^3}$! Using **Bernstein's inequality** replaces $\big(\frac{1}{1-\gamma}\big)^2$ variance per step with $\sigma_{P}^2(V^*)$, shaving off a full $\frac{1}{1-\gamma}$ factor to reach the **minimax optimal** $\tilde{O}\big(\frac{SA}{(1-\gamma)^3 \epsilon^2}\big)$!
   - **Absorbing MDP Trick:** Decouples the statistical dependence between $\hat{V}^*$ and $\hat{P}(\cdot \mid s, a)$ by constructing a leave-one-out MDP where state $s$ becomes absorbing.

### 2.2 UCBVI: Optimistic Value Iteration & Regret Proof Sketch (AJKS Ch. 7)
In episodic MDPs ($H$ steps/episode, $K$ episodes, total steps $T = HK$), cumulative regret is:
$$\text{Regret}(K) = \sum_{k=1}^K \Big(V_1^*(s_{k,1}) - V_1^{\pi_k}(s_{k,1})\Big)$$
At episode $k$, **UCBVI** computes optimistic $Q_k^h$ backwards $h = H, \dots, 1$ using empirical counts $N_k(s, a)$:
$$Q_k^h(s, a) = \min\Big(H,\; r(s, a) + b_k(s, a) + \hat{P}_k(\cdot \mid s, a)^T V_k^{h+1}\Big), \qquad b_k(s, a) = c \cdot H \sqrt{\frac{\ln(SAHK/\delta)}{\max(1, N_k(s, a))}}$$
1. **Optimism:** With probability $\ge 1 - \delta$, $Q_k^h(s, a) \ge Q^{*, h}(s, a)$ and $V_k^1(s_{k,1}) \ge V_1^*(s_{k,1})$ for all $k, h$.
2. **Regret Decomposition:**
   $$V_1^*(s_{k,1}) - V_1^{\pi_k}(s_{k,1}) \le V_k^1(s_{k,1}) - V_1^{\pi_k}(s_{k,1}) \approx \sum_{h=1}^H \big(2 b_k(s_{k,h}, a_{k,h}) + \text{martingale noise}\big)$$
3. **Pigeonhole / Elliptical Sum:** Over all $K$ episodes, each time $(s, a)$ is visited $N_k(s, a)$ increments by $1$, so $\sum_{k,h} \frac{1}{\sqrt{N_k(s_{k,h}, a_{k,h})}} \le \sum_{s,a} \sum_{n=1}^{N_K(s,a)} \frac{1}{\sqrt{n}} \le 2\sqrt{S A H K}$ (by Cauchy-Schwarz)! Multiplying by $H$ gives $\tilde{O}(\sqrt{H^4 S A K})$ with Hoeffding bonuses, and $\tilde{O}(\sqrt{H^3 S A K}) = \tilde{O}(\sqrt{H^2 S A T})$ with Bernstein bonuses!

---

## 3. Worked Numericals

### Numerical 1: Generative Model Sample Complexity Scaling
A tabular MDP has $S = 20$ states, $A = 5$ actions, and $\gamma = 0.9$ ($\frac{1}{1-\gamma} = 10$). Using the minimax scaling $\frac{SA}{(1-\gamma)^3 \epsilon^2}$, how many total simulator queries are needed for $\epsilon = 0.05$?

**Solution:**
$$N_{\text{total}} \approx \frac{20 \times 5}{(0.1)^3 (0.05)^2} = \frac{100}{10^{-3} \times 2.5 \times 10^{-3}} = \frac{100}{2.5 \times 10^{-6}} = \mathbf{40{,}000{,}000\text{ queries}}$$

### Numerical 2: Pigeonhole Sum for Regret
Suppose 1 state-action pair $(s, a)$ is visited $N = 100$ times across episodes. Bound $\sum_{n=1}^{100} \frac{1}{\sqrt{n}}$.

**Solution:**
Using $\sum_{n=1}^N \frac{1}{\sqrt{n}} \le \int_0^N \frac{1}{\sqrt{x}} dx = 2\sqrt{N}$:
$$\sum_{n=1}^{100} \frac{1}{\sqrt{n}} \le 2\sqrt{100} = \mathbf{20}$$

---

## 4. Common Pitfalls & Summary Checklist

- **Pitfall 1 — $\epsilon$-Greedy Fails Exponentially on Deep Chains:** On an $H$-step "combination lock" MDP where only one action advances and others reset to $0$, random $\epsilon$-greedy takes $\Omega(A^H)$ episodes to reach the goal, whereas UCBVI takes polynomial $O(H^3 S A)$ episodes!
- **Checklist:** [ ] Contrast Hoeffding vs. Bernstein generative-model sample complexity; [ ] Explain UCBVI optimism + pigeonhole sum; [ ] Run [ch05_sample_complexity_pytorch.py](ch05_sample_complexity_pytorch.py).
