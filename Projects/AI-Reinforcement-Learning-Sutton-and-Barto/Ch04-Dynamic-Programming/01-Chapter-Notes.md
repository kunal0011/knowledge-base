# Chapter 4: Dynamic Programming (Policy & Value Iteration)

| Field | Details |
| :--- | :--- |
| **Module** | [Sutton & Barto RL Index](../README.md) |
| **Book Chapters** | Ch. 4 (Dynamic Programming) |
| **Prerequisites** | [Ch 3 Finite MDPs & Bellman Equations](../Ch03-Finite-MDPs-and-Bellman-Equations/01-Chapter-Notes.md) |
| **Companion Lab** | [ch04_dp.py](ch04_dp.py) |
| **Solved Numericals** | [02-Solved-Numericals.md](02-Solved-Numericals.md) |
| **Key Concepts** | Iterative policy evaluation, Policy improvement theorem, Policy iteration, Value iteration, $\gamma$-contraction |

---

## 1. Chapter Overview & Visual Architecture

Chapter 4 turns the Bellman equations of Chapter 3 into **exact planning algorithms** when the full MDP dynamics $p(s', r \mid s, a)$ are known. By alternating evaluation and greedy improvement—or fusing them into Value Iteration—Dynamic Programming converges to $v_*$ and $\pi_*$ without $O(|\mathcal{S}|^3)$ matrix inversion.

```mermaid
flowchart LR
    V0["Initialize V(s) and pi(s)"] --> PE["Policy Evaluation (Bellman Expectation Backups)"]
    PE --> PI["Policy Improvement (Greedy argmax_a q_pi)"]
    PI --> CHK{"Policy Stable?"}
    CHK -- "No" --> PE
    CHK -- "Yes" --> OPT["Optimal Policy pi* and v*"]
```

---

## 2. Beginner Intuition ("Why This Exists")

Solving $(\mathbf{I} - \gamma \mathbf{P}_\pi)\mathbf{v}_\pi = \mathbf{r}_\pi$ by Gaussian elimination costs $O(|\mathcal{S}|^3)$, which breaks even for moderate grids or board games—and does not directly solve the nonlinear $\max_a$ in Bellman optimality.

Dynamic Programming replaces one giant matrix solve with repeated **local backups**: each state updates its estimate using its neighbors' current estimates (**bootstrapping**). Because future rewards are discounted by $\gamma < 1$, errors shrink geometrically on every sweep.

---

## 3. Core Mathematics & Derivations

Let $\mathbf{V}_k \in \mathbb{R}^{|\mathcal{S}|}$ be the value estimate vector at sweep $k$.

### 3.1 Policy Evaluation, Improvement & Policy Iteration

1. **Iterative Policy Evaluation:** Repeatedly apply the Bellman expectation operator $\mathcal{T}^\pi$:

$$
V_{k+1}(s) \leftarrow \sum_a \pi(a \mid s) \sum_{s', r} p(s', r \mid s, a)\big[r + \gamma V_k(s')\big]
$$

2. **Policy Improvement Theorem:** Given $v_\pi$, define the greedy policy $\pi'(s) = \arg\max_a q_\pi(s, a)$. Because $q_\pi(s, \pi'(s)) \ge v_\pi(s)$ for all $s \in \mathcal{S}$, unrolling the Bellman inequality guarantees:

$$
v_{\pi'}(s) \ge v_\pi(s) \quad \forall s \in \mathcal{S}
$$

3. **Policy Iteration:** Alternate Evaluation ($V \to v_\pi$) $\to$ Greedy Improvement ($\pi \to \pi'$) until the policy stabilizes (typically in very few outer iterations).

### 3.2 Value Iteration (Truncated Evaluation)

Combine improvement and a **single** 1-step evaluation sweep into the Bellman optimality operator $\mathcal{T}^*$:

$$
V_{k+1}(s) \leftarrow (\mathcal{T}^* V_k)(s) = \max_a \sum_{s', r} p(s', r \mid s, a)\big[r + \gamma V_k(s')\big]
$$

Because $\mathcal{T}^*$ is a **$\gamma$-contraction** in $\Vert \cdot \Vert_\infty$:

$$
\Vert \mathcal{T}^* \mathbf{U} - \mathcal{T}^* \mathbf{V} \Vert_\infty \le \gamma \Vert \mathbf{U} - \mathbf{V} \Vert_\infty
$$

Banach's Fixed Point Theorem guarantees $\mathbf{V}_k \to \mathbf{v}_*$ from *any* initial $\mathbf{V}_0 \in \mathbb{R}^{|\mathcal{S}|}$!

### 3.3 Step-by-Step "Trivial" Details Explained

**Why is $\mathcal{T}^*$ a $\gamma$-contraction in $\infty$-norm?**

Using $|\max_a f(a) - \max_a g(a)| \le \max_a |f(a) - g(a)|$:

$$
|\mathcal{T}^* U(s) - \mathcal{T}^* V(s)| \le \max_a \gamma \sum_{s'} p(s' \mid s, a) |U(s') - V(s')| \le \gamma \Vert \mathbf{U} - \mathbf{V} \Vert_\infty \sum_{s'} p(s' \mid s, a) = \gamma \Vert \mathbf{U} - \mathbf{V} \Vert_\infty
$$

---

## 4. Algorithms, Failure Modes & Edge Cases

### Algorithm: Value Iteration
1. Initialize $\mathbf{V}(s) \leftarrow 0$ for all $s \in \mathcal{S}$ and set tolerance $\theta > 0$.
2. Repeat:
   - $\Delta \leftarrow 0$.
   - For each $s \in \mathcal{S}$:
     - $v \leftarrow V(s)$.
     - $V(s) \leftarrow \max_a \sum_{s', r} p(s', r \mid s, a)[r + \gamma V(s')]$.
     - $\Delta \leftarrow \max(\Delta, |v - V(s)|)$.
   - Until $\Delta < \theta$.
3. Output deterministic policy $\pi(s) = \arg\max_a \sum_{s', r} p(s', r \mid s, a)[r + \gamma V(s')]$.

### Failure Modes & Edge Cases
- **Slow Convergence as $\gamma \to 1$:** Contraction rate is $\gamma^k$, so when $\gamma = 0.999$, errors shrink by only $0.1\%$ per sweep. Moreover, stopping at $\Vert \mathbf{V}_{k+1} - \mathbf{V}_k \Vert_\infty < \theta$ bounds the value error by $\frac{\gamma}{1 - \gamma}\theta$—which blows up as $\gamma \to 1$.
- **Requires Full Transition Model $p(s', r \mid s, a)$:** DP cannot run when dynamics are unknown (motivating model-free MC and TD in Ch. 5–6).
- **Curse of Dimensionality:** Sweeping every $s \in \mathcal{S}$ is impossible in continuous or high-dimensional state spaces (motivating function approximation in Ch. 9–11).

---

## 5. Lab & Companion Walkthrough

- **Python Lab ([ch04_dp.py](ch04_dp.py)):** Runs Value Iteration on a 2-state MDP with $\gamma = 0.9$, verifying exact intermediate sweeps $\mathbf{V}_1 = [1.0, 3.0]^\top$, $\mathbf{V}_2 = [2.7, 3.9]^\top$, and convergence to $\mathbf{v}_* = [2.7/0.19, 3.0/0.19]^\top$.
- **Solved Numericals ([02-Solved-Numericals.md](02-Solved-Numericals.md)):** Computes those exact Value Iteration sweeps by hand.

---

## 6. Summary, Key Takeaways & Navigation

- **Generalized Policy Iteration (GPI)** unifies Policy Iteration and Value Iteration as interacting evaluation and improvement steps.
- **Policy Improvement** is monotonic: greedy action selection w.r.t. $q_\pi$ never makes a policy worse.
- **$\gamma$-Contraction** guarantees global convergence of Value Iteration to a unique fixed point $\mathbf{v}_*$, regardless of initialization.

← [Previous: Ch 3 Finite MDPs & Bellman Equations](../Ch03-Finite-MDPs-and-Bellman-Equations/01-Chapter-Notes.md) | [Module Index](../README.md) | [Next: Ch 5–6 Monte Carlo & TD Learning](../Ch05-06-Monte-Carlo-and-TD-Learning/01-Chapter-Notes.md) →
