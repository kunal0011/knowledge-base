# Chapter 4: Dynamic Programming (Policy & Value Iteration)

> **Reference:** Sutton & Barto, *RL*, Ch. 4  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch04_dp.py](ch04_dp.py)

---

## 4.1 Policy Evaluation, Improvement & Policy Iteration

1. **Iterative Policy Evaluation:** Repeatedly apply Bellman expectation backup $V_{k+1}(s) \leftarrow \sum_a \pi(a \mid s) \sum_{s', r} p(s', r \mid s, a)[r + \gamma V_k(s')]$.
2. **Policy Improvement Theorem:** Making $\pi'(s) = \arg\max_a q_\pi(s, a)$ (greedy w.r.t. $v_\pi$) guarantees $v_{\pi'}(s) \ge v_\pi(s)$ everywhere!
3. **Policy Iteration:** Alternate Evaluation $\to$ Greedy Improvement $\to$ Evaluation until policy stabilizes (usually in just a few sweeps!).

---

## 4.2 Value Iteration (Truncated Evaluation)

Combine improvement and 1-step evaluation into a single Bellman optimality backup:

$$
V_{k+1}(s) \leftarrow \max_a \sum_{s', r} p(s', r \mid s, a) \big[ r + \gamma V_k(s') \big]
$$

Because the Bellman optimality operator $\mathcal{T}^*$ is a **$\gamma$-contraction** in $\|\cdot\|_\infty$ ($\|\mathcal{T}^* U - \mathcal{T}^* V\|_\infty \le \gamma \|U - V\|_\infty$), Banach's Fixed Point Theorem guarantees $V_k \to v_*$ from *any* $V_0$!

---

## 4.3 Step-by-Step "Trivial" Details Explained

- **Why is $\mathcal{T}^*$ a $\gamma$-contraction in $\infty$-norm?**
  Using $|\max_a f(a) - \max_a g(a)| \le \max_a |f(a) - g(a)|$:

$$
|\mathcal{T}^* U(s) - \mathcal{T}^* V(s)| \le \max_a \gamma \sum_{s'} p(s' \mid s, a) |U(s') - V(s')| \le \gamma \|U - V\|_\infty \sum_{s'} p(s' \mid s, a) = \gamma \|U - V\|_\infty
$$
