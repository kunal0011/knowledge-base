# Chapters 5–6: Solved Numericals

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch05_06_mc_td.py](ch05_06_mc_td.py)

---

### Type 1: TD(0) vs. MC Batch Update (Sutton & Barto Example 6.4!)
**Problem:** Two states $A, B$ ($\gamma = 1$). Observed 2 episodes: $(A, 0, B, 0)$ and $(B, 1)$. Starting from $V(A) = V(B) = 0$, what do **batch MC** and **batch TD(0)** converge to?

**Solution:**
- **MC:** Only sees $B \to 0$ (once) and $B \to 1$ (once), so $V_{\text{MC}}(B) = 0.5$. Since the only $A$ episode had return $0 + 0 = 0$, $V_{\text{MC}}(A) = 0$!
- **TD(0) (Certainty-Equivalence / Maximum Likelihood MDP):** $B$ has $V_{\text{TD}}(B) = 0.5$, and since $A$ transitions $100\%$ to $B$ with reward $0$, $V_{\text{TD}}(A) = 0 + V_{\text{TD}}(B) = 0.5$ (better generalization!).

---

### Type 2: SARSA vs. Q-Learning Single-Step Update
**Problem:** Given $\alpha = 0.5, \gamma = 0.9$, current $Q(s, a_1) = 2.0$, $Q(s', a_1) = 4.0$, $Q(s', a_2) = 1.0$. Transition $(s, a_1) \xrightarrow{R = 1} s'$, and next exploratory action is $A' = a_2$. Compute new $Q(s, a_1)$ under (a) SARSA and (b) Q-Learning.

**Solution:**
- **(a) SARSA (uses $A' = a_2$):** $2.0 + 0.5[1 + 0.9(1.0) - 2.0] = 2.0 + 0.5(-0.1) = 1.95$.
- **(b) Q-Learning (uses $\max_a Q(s', a) = 4.0$):** $2.0 + 0.5[1 + 0.9(4.0) - 2.0] = 2.0 + 0.5(2.6) = 3.30$.
