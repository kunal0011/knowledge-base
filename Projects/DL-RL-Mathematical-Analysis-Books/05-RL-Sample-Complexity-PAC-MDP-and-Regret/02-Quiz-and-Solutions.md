# Chapter 05 Quiz & Detailed Solutions

> **Topic:** Generative Model Sample Complexity, Hoeffding vs. Bernstein & UCBVI Regret  
> **Instructions:** Solve all 4 questions before expanding the solutions.

---

### Question 1
What is the **minimax optimal** total sample complexity (ignoring log factors) to find an $\epsilon$-optimal policy in a discounted tabular MDP with a generative model?
- (A) $\tilde{O}\left(\frac{S A}{(1 - \gamma) \epsilon^2}\right)$
- (B) $\tilde{O}\left(\frac{S A}{(1 - \gamma)^3 \epsilon^2}\right)$
- (C) $\tilde{O}\left(\frac{S^2 A}{(1 - \gamma)^4 \epsilon^2}\right)$
- (D) $\tilde{O}\left(\frac{A^{1/(1-\gamma)}}{\epsilon^2}\right)$

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Azar et al. (2013) proved the $\Omega\big(\frac{SA}{(1-\gamma)^3 \epsilon^2}\big)$ lower bound, and Agarwal, Kakade & Yang (2020) proved Model-Based Planning achieves it for all $\epsilon \in (0, 1/(1-\gamma)]$ via the absorbing MDP construction.

</details>

---

### Question 2
In **UCBVI** (Optimistic Value Iteration), why do we add the bonus $b_k(s, a) \propto H / \sqrt{N_k(s, a)}$ to the empirical Bellman backup?
- (A) To guarantee **optimism** ($Q_k(s, a) \ge Q^*(s, a)$ with high probability), forcing the agent to visit under-explored $(s, a)$ pairs until $b_k$ shrinks.
- (B) To shrink Q-values toward zero for $L_2$ regularization.
- (C) To eliminate the discount factor $\gamma$.
- (D) To make the MDP deterministic.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(A)**

**Step-by-Step Explanation:**
Optimism ensures that either the agent achieves near-optimal reward, or it visits an uncertain state-action pair and shrinks $b_k(s, a)$, bounding cumulative regret by the sum of bonuses $\tilde{O}(\sqrt{H^3 S A K})$.

</details>

---

### Question 3 (Numerical)
If the discount factor increases from $\gamma = 0.9$ (horizon $10$) to $\gamma = 0.98$ (horizon $50$), by what factor does the minimax generative-model sample complexity $\frac{SA}{(1-\gamma)^3 \epsilon^2}$ increase (holding $S, A, \epsilon$ fixed)?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`125x`**

**Step-by-Step Explanation:**
Effective horizon grows by $\frac{1 - 0.9}{1 - 0.98} = \frac{0.1}{0.02} = 5\times$. Cubing the horizon factor gives $5^3 = 125\times$ more samples!

</details>

---

### Question 4 (Numerical)
In an online bandit/tabular RL problem with $T = 10{,}000$ episodes, an algorithm achieves cumulative regret $\text{Regret}(T) = 50 \sqrt{T}$. What is the **average per-episode regret** $\frac{\text{Regret}(T)}{T}$?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`0.5`**

**Step-by-Step Explanation:**
$$\frac{50\sqrt{10{,}000}}{10{,}000} = \frac{50 \times 100}{10{,}000} = \frac{5{,}000}{10{,}000} = 0.5$$
Because regret is sublinear $O(\sqrt{T})$, average regret decays as $O(1/\sqrt{T}) \to 0$!

</details>
