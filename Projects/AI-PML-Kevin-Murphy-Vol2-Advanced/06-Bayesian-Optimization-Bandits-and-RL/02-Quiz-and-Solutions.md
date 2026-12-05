# Module 06: Quiz & Detailed Solutions

> **Topic:** Expected Improvement (EI), GP-UCB, Thompson Sampling & Control as Inference  
> **Instructions:** Solve all 4 questions before expanding the solutions.

---

### Question 1
In **Expected Improvement (EI)** $\text{EI}(\mathbf{x}) = (\mu(\mathbf{x}) - f^+)\Phi(z_0) + \sigma(\mathbf{x})\phi(z_0)$, what is $\text{EI}(\mathbf{x}_i)$ at a **noiseless** point $\mathbf{x}_i$ that has already been evaluated?
- (A) $\sigma(\mathbf{x}_i) = 1.0$
- (B) **$0$**, because $\mu(\mathbf{x}_i) = f(\mathbf{x}_i) \le f^+$ and posterior uncertainty $\sigma(\mathbf{x}_i) = 0$
- (C) $f^+$
- (D) $+\infty$

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
At any noiselessly observed point $\mathbf{x}_i$, the GP posterior collapses to $\sigma(\mathbf{x}_i) = 0$ and $\mu(\mathbf{x}_i) = f(\mathbf{x}_i) \le f^+$, so $\max(0, f(\mathbf{x}_i) - f^+) = 0$ and EI automatically avoids re-evaluating already-known points!

</details>

---

### Question 2 (Numerical)
Suppose the current best observation is $f^+ = 1.0$, and a candidate $\mathbf{x}$ has GP posterior $\mu(\mathbf{x}) = 2.0, \sigma(\mathbf{x}) = 1.0$. Using $\Phi(1) \approx 0.8413$ and $\phi(1) \approx 0.2420$, compute $\text{EI}(\mathbf{x})$. *(Round to 4 decimal places.)*

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`1.0833`**

**Step-by-Step Explanation:**
1. $z_0 = \frac{2.0 - 1.0}{1.0} = 1.0$.
2. $\text{EI}(\mathbf{x}) = (2.0 - 1.0)\Phi(1) + 1.0\phi(1) = 1.0(0.8413) + 1.0(0.2420) = 1.0833$.

</details>

---

### Question 3
In **Control as Inference**, maximizing the Variational ELBO over trajectories conditioned on optimality $\mathcal{O}_{1:T} = 1$ yields which RL objective?
- (A) Hard-margin SVM
- (B) **Maximum Entropy RL** ($\mathbb{E}_\pi[\sum_t r(s_t, a_t) + \alpha \mathcal{H}(\pi(\cdot \mid s_t))]$)
- (C) Deterministic Q-learning with $\alpha = 0$
- (D) Tabular Monte Carlo without entropy

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Minimizing $D_{\text{KL}}(q(\tau) \| p(\tau \mid \mathcal{O}_{1:T} = 1))$ trades off expected log-optimality ($\sum r / \alpha$) with entropy of the trajectory policy $q(a_t \mid s_t)$, recovering Soft Actor-Critic / Soft Q-Learning!

</details>

---

### Question 4
How does **Thompson Sampling** balance exploration and exploitation in a multi-armed bandit?
- (A) By always picking the arm with highest empirical mean.
- (B) By sampling a parameter vector $\theta_t \sim p(\theta \mid \mathcal{D}_t)$ from the posterior at each step and choosing the arm that is optimal under $\theta_t$ (matching the posterior probability that each arm is optimal).
- (C) By exploring uniformly at random forever.
- (D) By computing the exact Gittins index in closed form.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Arms with high uncertainty have wide posteriors, so their sampled $\theta_{t,a}$ occasionally exceeds the current leader—naturally driving exploration early and decaying smoothly as posteriors concentrate!

</details>
