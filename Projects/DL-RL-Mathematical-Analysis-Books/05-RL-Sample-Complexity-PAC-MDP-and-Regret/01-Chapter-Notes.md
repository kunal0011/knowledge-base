# Chapter 05 (RL Math Analysis): Sample Complexity (Generative Model) and Regret Bounds (UCBVI)

> **Book:** Agarwal, Jiang, Kakade & Sun (*Reinforcement Learning: Theory and Algorithms*, Ch. 2 & Ch. 7)  
> **Companion Lab:** [ch05_sample_complexity_pytorch.py](ch05_sample_complexity_pytorch.py)

---

## 1. Key Intuition (How Many Samples Does RL Really Need?)

In supervised learning, Hoeffding's inequality tells us we need $O(1/\epsilon^2)$ samples to estimate a mean to accuracy $\epsilon$.
In Reinforcement Learning with $S$ states, $A$ actions, and effective horizon $H = \frac{1}{1-\gamma}$:
1. **With a Generative Model (Simulator, AJKS Ch. 2):** Suppose we can query *any* $(s, a)$ pair $N$ times to estimate $\hat{P}(\cdot \mid s, a)$ and run Value Iteration on $\hat{M}$. A naive Hoeffding bound gives $O\big(\frac{SA}{(1-\gamma)^4 \epsilon^2}\big)$ samples, while **variance-aware Bernstein + absorbing-MDP** analysis achieves the **minimax optimal** bound $\tilde{O}\big(\frac{SA}{(1-\gamma)^3 \epsilon^2}\big)$!
2. **Online Episodic RL (No Simulator, AJKS Ch. 7):** The agent must explore unknown states! Using **Optimism in the Face of Uncertainty (UCBVI / Azar et al., 2017)**, regret over $K$ episodes (horizon $H$) scales as $\tilde{O}\big(\sqrt{H^3 S A K}\big)$ (or $\tilde{O}(\sqrt{H^2 S A K})$ with Bernstein bonuses)—avoiding exponential $A^H$ exploration!

---

## 2. Rigorous Mathematical Formulations & Derivations

### 2.1 Naive Generative Model Sample Complexity via Simulation Lemma
If we draw $N$ samples from $P(\cdot \mid s, a)$ for each of the $SA$ pairs, what is the $L_1$ error $\|\hat{P}(\cdot \mid s, a) - P(\cdot \mid s, a)\|_1$?
Wait: by **Weissman's $L_1$ concentration inequality** (or union bound over $2^S$ subsets / direct Hoeffding on $V^*$!), for a **single fixed** value function $V$ with $\|V\|_\infty \le \frac{1}{1-\gamma}$:
$$\Big|\big(\hat{P} - P\big)V(s, a)\Big| \le \frac{1}{1 - \gamma}\sqrt{\frac{\ln(2 SA / \delta)}{2N}}$$
**Crucial subtlety:** In Model-Based Value Iteration, $\hat{V}^*$ depends on $\hat{P}$, so we cannot apply Hoeffding directly to $(\hat{P} - P)\hat{V}^*$ without either:
- Bounding $\|\hat{P} - P\|_1 \le \sqrt{\frac{2 S \ln(2 SA / \delta)}{N}}$ (adds an extra factor of $S$!), OR
- Using the **Absorbing MDP / Leave-One-Out** trick (Agarwal et al., 2020) to decouple $\hat{V}^*$ from $\hat{P}(s, a)$, achieving the tight $\tilde{O}\big(\frac{SA}{(1-\gamma)^3 \epsilon^2}\big)$!

### 2.2 UCBVI: Optimistic Value Iteration for Online Regret
At episode $k$, for each $(s, a)$ visited $N_k(s, a)$ times, add a Hoeffding exploration bonus:
$$b_k(s, a) = H \sqrt{\frac{2 \ln(2 S A H K / \delta)}{\max(1, N_k(s, a))}}$$
Compute optimistic Q-values backwards $h = H, \dots, 1$:
$$Q_k^h(s, a) = \min\Big(H,\; r(s, a) + b_k(s, a) + \hat{P}_k(\cdot \mid s, a)^T V_k^{h+1}\Big)$$
Because $Q_k^h(s, a) \ge Q^{*, h}(s, a)$ with high probability (**optimism**), the regret per episode is bounded purely by the sum of bonuses along the visited trajectory $\sum_{h=1}^H b_k(s_h, a_h) \propto H \sum_{h=1}^H \frac{1}{\sqrt{N_k(s_h, a_h)}}$. Summing $\sum_{k=1}^K \frac{1}{\sqrt{N_k}} \le 2\sqrt{SAK}$ yields sublinear regret $\tilde{O}\big(\sqrt{H^4 S A K}\big)$ (and $\tilde{O}(\sqrt{H^3 S A K})$ with Bernstein bonuses)!

---

## 3. Worked Numericals

### Numerical 1: Generative Model Sample Complexity Scaling
A tabular MDP has $S = 10$ states, $A = 4$ actions, and $\gamma = 0.9$ (effective horizon $\frac{1}{1-\gamma} = 10$). Using the minimax sample complexity scaling $N_{\text{total}} \approx \frac{S A}{(1-\gamma)^3 \epsilon^2}$, how many total simulator queries are needed for $\epsilon = 0.1$?

**Solution:**
$$N_{\text{total}} \approx \frac{10 \times 4}{(0.1)^3 (0.1)^2} = \frac{40}{10^{-3} \times 10^{-2}} = 40 \times 10^5 = \mathbf{4{,}000{,}000\text{ queries}}$$
Notice how $(1 - \gamma)^3 = 10^{-3}$ dominates!

---

## 4. Checklist
- [ ] Explain why $\hat{V}^*$ being correlated with $\hat{P}$ breaks naive Hoeffding and how absorbing MDPs fix it.
- [ ] Explain how UCB bonuses guarantee optimism $Q_k \ge Q^*$ and sublinear $\tilde{O}(\sqrt{K})$ regret.
- [ ] Run [ch05_sample_complexity_pytorch.py](ch05_sample_complexity_pytorch.py) to test UCBVI vs. $\epsilon$-greedy regret on a RiverSwim-style exploration MDP.
