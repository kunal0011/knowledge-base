# Chapter 04 Quiz & Detailed Solutions

> **Topic:** Bellman Contraction, Greedy Suboptimality, Performance Difference Lemma & Simulation Lemma  
> **Instructions:** Solve all 6 questions before expanding the solutions.

---

### Question 1
In the **Performance Difference Lemma** $V^{\pi'}(\mu) - V^\pi(\mu) = \frac{1}{1-\gamma} \mathbb{E}_{s \sim d_\mu^{\pi'}, a \sim \pi'(\cdot \mid s)}[A^\pi(s, a)]$, which policy's state visitation distribution $d_\mu$ is used in the expectation?
- (A) The old policy $d_\mu^\pi$
- (B) The **new policy $d_\mu^{\pi'}$**
- (C) The uniform distribution over $\mathcal{S}$
- (D) The initial distribution $\mu$ only

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
The telescoping sum runs along trajectories sampled from $\pi'$, so the expectation is strictly under $d_\mu^{\pi'}$.

</details>

---

### Question 2 (Numerical)
Suppose $\gamma = 0.95$ and Q-learning produces an estimate $\hat{Q}$ with $\|\hat{Q} - Q^*\|_\infty \le 0.1$. Using $\|V^* - V^{\hat{\pi}}\|_\infty \le \frac{2\epsilon}{1 - \gamma}$ (or $\frac{2\gamma\epsilon}{1-\gamma}$ when $\hat{Q} = \mathcal{T}\hat{V}$ with $\|\hat{V}-V^*\|_\infty \le \epsilon$), what is the bound $\frac{2\gamma\epsilon}{1-\gamma}$?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`3.8`** (and $\frac{2\epsilon}{1-\gamma} = 4.0$)

**Step-by-Step Explanation:**
$\frac{2(0.95)(0.1)}{1 - 0.95} = \frac{0.19}{0.05} = 3.8$.

</details>

---

### Question 3 (Numerical)
In the **Simulation Lemma** with rewards in $[0, 1]$, $\gamma = 0.9$, $\epsilon_r = 0$, and transition $L_1$ error $\epsilon_P = 0.02$, what is the upper bound on $\|V_M^\pi - V_{\hat{M}}^\pi\|_\infty$?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`1.8`**

**Step-by-Step Explanation:**
$$\|V_M^\pi - V_{\hat{M}}^\pi\|_\infty \le \frac{0}{1 - 0.9} + \frac{0.9 \times 0.02}{(1 - 0.9)^2} = \frac{0.018}{0.01} = 1.8$$

</details>

---

### Question 4
If $V_0$ has initial error $\|V_0 - V^*\|_\infty = 10$ and $\gamma = 0.5$, after how many iterations $k$ of exact Value Iteration $V_{k+1} = \mathcal{T}^* V_k$ is $\|V_k - V^*\|_\infty \le 0.1$ guaranteed?
- (A) $k = 5$
- (B) $k = 7$ (since $10 \times 0.5^7 = 10/128 \approx 0.078 \le 0.1$)
- (C) $k = 20$
- (D) $k = 100$

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
$10 \times (0.5)^k \le 0.1 \iff 2^k \ge 100 \implies k \ge 7$ ($2^7 = 128$).

</details>

---

### Question 5
In the proof of $\gamma$-contraction of $\mathcal{T}^*$, which key inequality bounds $|\max_a f(a) - \max_a g(a)|$?
- (A) $|\max_a f(a) - \max_a g(a)| \le \max_a |f(a) - g(a)|$
- (B) $|\max_a f(a) - \max_a g(a)| \ge \sum_a |f(a) - g(a)|$
- (C) Cauchy-Schwarz
- (D) Jensen's inequality

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(A)**

**Step-by-Step Explanation:**
For any $a$, $f(a) \le g(a) + \max_{a'} |f(a') - g(a')|$, so taking $\max_a$ gives $\max_a f(a) - \max_a g(a) \le \max_a |f(a) - g(a)|$ (and symmetrically with $f, g$ swapped).

</details>

---

### Question 6
In the Simulation Lemma proof, why is Hölder's inequality applied to $\big|(P^\pi - \hat{P}^\pi) V_M^\pi\big|$?
- (A) It pairs the **$L_1$ norm** $\|P^\pi - \hat{P}^\pi\|_1 \le \epsilon_P$ with the **$L_\infty$ norm** $\|V_M^\pi\|_\infty \le \frac{1}{1-\gamma}$.
- (B) It converts $L_\infty$ to $L_0$.
- (C) It eliminates $\gamma$.
- (D) It proves $\mathcal{T}^*$ is linear.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(A)**

**Step-by-Step Explanation:**
Because $L_1$ and $L_\infty$ are dual norms, $|\langle \mathbf{u}, \mathbf{v}\rangle| \le \|\mathbf{u}\|_1 \|\mathbf{v}\|_\infty$, matching total variation distance $\epsilon_P$ with bounded return $\frac{1}{1-\gamma}$.

</details>
