# Chapter 06 Quiz & Detailed Solutions

> **Topic:** Global Convergence of Policy Gradients, Gradient Domination & Natural PG / Mirror Descent  
> **Instructions:** Solve all 6 questions before expanding the solutions.

---

### Question 1
Even though $V^{\pi_\theta}(\rho)$ is **non-convex** in Softmax parameters $\theta$, why does **Natural Policy Gradient (NPG)** converge to the **global optimum** at a dimension-free $O(1/T)$ rate?
- (A) Because NPG preconditioning cancels the $\pi_\theta(a \mid s)$ and $d_\rho^{\pi_\theta}(s)$ scaling factors, turning the update into **Multiplicative Weights / Mirror Descent** $\pi_{t+1}(a \mid s) \propto \pi_t(a \mid s) \exp(\eta Q^{\pi_t}(s, a))$.
- (B) Because $V^{\pi_\theta}$ is strictly convex in $\theta$.
- (C) Because NPG uses a replay buffer.
- (D) Because NPG sets $\gamma = 0$.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(A)**

**Step-by-Step Explanation:**
NPG preconditions by $F_\rho(\theta)^\dagger$, turning the update into exact Mirror Descent on $Q^{\pi_t}(s, a)$ and yielding $V^* - V^{\pi_T} \le O\big(\frac{\log|\mathcal{A}|}{(1-\gamma)^2 T}\big)$.

</details>

---

### Question 2 (Numerical)
At state $s$, $\pi_0(\cdot \mid s) = [0.5, 0.5]$ and $Q^{\pi_0}(s, \cdot) = [4.0, 2.0]$. Perform one step of tabular NPG $\pi_1(a \mid s) \propto \pi_0(a \mid s) \exp(\eta Q^{\pi_0}(s, a))$ with $\eta = 0.5$. *(Round to 4 decimal places.)*

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`[0.7311, 0.2689]`**

**Step-by-Step Explanation:**
$\pi_1(a_1) = \frac{e^{0.5(4)}}{e^{0.5(4)} + e^{0.5(2)}} = \frac{e^2}{e^2 + e^1} = \frac{1}{1 + e^{-1}} \approx 0.7311$, and $\pi_1(a_2) \approx 0.2689$.

</details>

---

### Question 3
In vanilla Softmax Policy Gradient $\frac{\partial V^{\pi_\theta}(\rho)}{\partial \theta_{s,a}} = \frac{1}{1-\gamma} d_\rho^{\pi_\theta}(s)\pi_\theta(a\mid s)A^{\pi_\theta}(s, a)$, what condition ensures that a stationary point ($\nabla_\theta V = \mathbf{0}$) is **globally optimal**?
- (A) $\rho(s) > 0$ for all states $s \in \mathcal{S}$ (ensuring $d_\rho^{\pi_\theta}(s) > 0$ everywhere) and $\pi_\theta(a \mid s) > 0$ (strictly positive Softmax probabilities).
- (B) $\gamma = 1$.
- (C) Deterministic policy initialization ($\pi_\theta \in \{0, 1\}$).
- (D) Zero reward everywhere.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(A)**

**Step-by-Step Explanation:**
Because $\pi_\theta(a \mid s) > 0$ for finite $\theta$ and $d_\rho^{\pi_\theta}(s) \ge (1-\gamma)\rho(s) > 0$, $\nabla_\theta V = \mathbf{0}$ forces $A^{\pi_\theta}(s, a) = 0$ for all $(s, a)$, which by the Performance Difference Lemma implies $V^* - V^{\pi_\theta} = 0$.

</details>

---

### Question 4 (Numerical)
Using the NPG convergence bound $V^*(\rho) - V^{\pi_T}(\rho) \le \frac{\ln |\mathcal{A}|}{(1 - \gamma)^2 T}$, if $|\mathcal{A}| = e^2 \approx 7.39$, $\gamma = 0.9$, and $T = 1{,}000$, what is the guaranteed suboptimality upper bound?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`0.20`**

**Step-by-Step Explanation:**
$$\frac{\ln(e^2)}{(1 - 0.9)^2 \times 1{,}000} = \frac{2}{0.01 \times 1{,}000} = \frac{2}{10} = 0.20$$

</details>

---

### Question 5
Why can **vanilla Softmax Policy Gradient** take exponentially many steps to escape a flat plateau even though it has no suboptimal local maxima?
- (A) Because the gradient $\frac{\partial V^{\pi_\theta}}{\partial \theta_{s, a}}$ is multiplied by $\pi_\theta(a \mid s)$, so if a good action starts with tiny probability $\pi_\theta(a^* \mid s) \approx 0$, its gradient nearly vanishes!
- (B) Because Softmax is not differentiable.
- (C) Because $A^\pi(s, a)$ is always negative.
- (D) Because $\gamma > 1$.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(A)**

**Step-by-Step Explanation:**
Li et al. (2021) proved vanilla Softmax PG can suffer $\Omega(e^{1/(1-\gamma)})$ slowdowns due to vanishing $\pi_\theta(a^*\mid s)$ factors, whereas NPG cancels $\pi_\theta(a\mid s)$ completely!

</details>

---

### Question 6
What happens to the convergence rate of **Natural Policy Gradient (NPG)** when **entropy regularization** $+\tau \mathcal{H}(\pi(\cdot \mid s))$ is added to the objective?
- (A) It slows down to $O(1/\sqrt{T})$.
- (B) It accelerates from sublinear $O(1/T)$ to **linear (geometric) convergence $O(e^{-c T})$**!
- (C) It diverges.
- (D) It becomes equivalent to random search.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Entropy regularization makes the objective strongly concave in the policy distribution (in Mirror Descent geometry), accelerating NPG to fast linear/geometric convergence $O(e^{-cT})$ (Cen et al., 2022).

</details>
