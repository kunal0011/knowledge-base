# Week 10: Actor-Critic Methods, GAE, TRPO, and PPO

> **Course:** Reinforcement Learning (IIT Madras / IISc NPTEL Style)  
> **Prerequisites:** [Week 09: Policy Gradient & REINFORCE](../Week-09-Policy-Gradient-and-REINFORCE/01-Lecture-Notes.md)  
> **Companion Lab:** [week10_ppo_gae_pytorch.py](week10_ppo_gae_pytorch.py)

---

## 1. Intuition & Motivation (101 Story)

In **Week 09**, we derived REINFORCE:

$$
\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\left[\sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t) \big(G_t - b(s_t)\big)\right]
$$

REINFORCE is unbiased, but it suffers from two crippling practical flaws:
1. **High Variance & Delayed Credit Assignment:** Because $G_t = \sum_{k=t}^{T-1} \gamma^{k-t} r_{k+1}$ sums *all* future rewards until the episode terminates, an agent playing a 1,000-step Atari game cannot update its policy mid-episode, and random noise from step $t+500$ pollutes the gradient estimate for the action taken at step $t$.
2. **Destructive Policy Updates:** Standard policy gradient steps take $\theta \leftarrow \theta + \alpha \nabla_\theta J(\theta)$ in *parameter space*. A small step in $\theta$ can cause a catastrophic collapse in *policy space* (e.g., an action probability drops from $0.9$ to $0.01$), after which the agent collects terrible trajectories and never recovers.

**Actor-Critic**, **Generalized Advantage Estimation (GAE)**, **TRPO**, and **PPO** solve both problems:
- **Actor-Critic** replaces the noisy Monte Carlo return $G_t$ with a learned **Critic** $V_\phi(s)$ that bootstraps at every step, reducing variance and enabling online updates.
- **GAE** smoothly interpolates between low-variance 1-step TD and low-bias Monte Carlo returns via an exponentially weighted average of $n$-step advantages.
- **TRPO & PPO** constrain the step size in **policy distribution space** (using KL divergence or probability ratio clipping) so that each update monotonically improves performance without policy collapse.

---

## 2. Key Idea & Geometric Interpretation

### 2.1 Advantage Actor-Critic (A2C / A3C)
Instead of asking *"How good was the entire trajectory?"*, the **Critic** $V_\phi(s)$ estimates the expected return from state $s$, and the **Actor** $\pi_\theta(a \mid s)$ is updated using the **TD error** $\delta_t$:

$$
\delta_t = r_{t+1} + \gamma V_\phi(s_{t+1}) - V_\phi(s_t)
$$

Crucially, $\delta_t$ is an **unbiased estimate of the true Advantage** $A^{\pi}(s_t, a_t) = Q^{\pi}(s_t, a_t) - V^{\pi}(s_t)$ when $V_\phi = V^\pi$:

$$
\mathbb{E}_{s_{t+1}, r_{t+1}}\big[\delta_t \mid s_t, a_t\big] = \mathbb{E}[r_{t+1} + \gamma V^\pi(s_{t+1}) \mid s_t, a_t] - V^\pi(s_t) = Q^\pi(s_t, a_t) - V^\pi(s_t) = A^\pi(s_t, a_t)
$$

### 2.2 Geometry of Trust Regions vs. Parameter Steps
Consider two parameterizations of a Gaussian policy $\mathcal{N}(\mu_\theta, \sigma^2)$:
- When $\sigma = 10$, shifting $\mu$ by $\Delta \mu = 0.5$ barely changes the distribution ($D_{\text{KL}} \approx 0.001$).
- When $\sigma = 0.01$, shifting $\mu$ by $\Delta \mu = 0.5$ moves the distribution by $50$ standard deviations ($D_{\text{KL}} = 1250$)!

Euclidean distance $\|\theta_{\text{new}} - \theta_{\text{old}}\|_2$ is blind to this curvature. **Natural Policy Gradient / TRPO** measures step size using the **KL divergence** $D_{\text{KL}}(\pi_{\theta_{\text{old}}} \| \pi_\theta)$, whose second-order Taylor expansion defines a Riemannian metric given by the **Fisher Information Matrix** $F$. **PPO** achieves the same protective "trust region" effect using a simple clipped objective without second-order Hessian-vector products.

---

## 3. Mathematical Formulation & Complete Derivations

### 3.1 Generalized Advantage Estimation (GAE) Derivation (Schulman et al., 2016)
Define the 1-step TD residual at time $t$:

$$
\delta_t^V = r_{t+1} + \gamma V(s_{t+1}) - V(s_t)
$$

Now write the $k$-step advantage estimator $\hat{A}_t^{(k)}$ using $k$-step bootstrapping:

$$
\begin{aligned}
\hat{A}_t^{(1)} &= \delta_t^V = r_{t+1} + \gamma V(s_{t+1}) - V(s_t) \\
\hat{A}_t^{(2)} &= r_{t+1} + \gamma r_{t+2} + \gamma^2 V(s_{t+2}) - V(s_t) \\
&= \big(r_{t+1} + \gamma V(s_{t+1}) - V(s_t)\big) + \gamma\big(r_{t+2} + \gamma V(s_{t+2}) - V(s_{t+1})\big) = \delta_t^V + \gamma \delta_{t+1}^V
\end{aligned}
$$

By induction, the $k$-step estimator telescopes cleanly into a discounted sum of TD errors:

$$
\hat{A}_t^{(k)} = \sum_{l=0}^{k-1} \gamma^l \delta_{t+l}^V
$$

**GAE($\gamma, \lambda$)** takes the exponentially weighted average of all $k$-step estimators with weights $(1 - \lambda)\lambda^{k-1}$:

$$
\begin{aligned}
\hat{A}_t^{\text{GAE}(\gamma,\lambda)} &= (1 - \lambda)\left(\hat{A}_t^{(1)} + \lambda \hat{A}_t^{(2)} + \lambda^2 \hat{A}_t^{(3)} + \dots\right) \\
&= (1 - \lambda)\Big(\delta_t^V + \lambda(\delta_t^V + \gamma \delta_{t+1}^V) + \lambda^2(\delta_t^V + \gamma \delta_{t+1}^V + \gamma^2 \delta_{t+2}^V) + \dots\Big) \\
&= (1 - \lambda)\Big(\delta_t^V(1 + \lambda + \lambda^2 + \dots) + \gamma \delta_{t+1}^V(\lambda + \lambda^2 + \dots) + \gamma^2 \delta_{t+2}^V(\lambda^2 + \dots) + \dots\Big) \\
&= (1 - \lambda)\sum_{l=0}^{\infty} \gamma^l \delta_{t+l}^V \frac{\lambda^l}{1 - \lambda} = \sum_{l=0}^{\infty} (\gamma \lambda)^l \delta_{t+l}^V
\end{aligned}
$$

**Backward Recursion:** For a finite rollout of length $T$, GAE is computed in $O(T)$ time backwards from $t = T-1$ down to $0$:

$$
\hat{A}_t = \delta_t^V + (\gamma \lambda)\hat{A}_{t+1}, \qquad \hat{A}_T = 0
$$

- When $\lambda = 0$: $\hat{A}_t = \delta_t^V$ (1-step TD, lowest variance, biased if $V \neq V^\pi$).
- When $\lambda = 1$: $\hat{A}_t = \sum_{l=0}^{\infty} \gamma^l \delta_{t+l}^V = G_t - V(s_t)$ (Monte Carlo with baseline, unbiased, highest variance).

### 3.2 Performance Difference Lemma & TRPO Surrogate
Kakade & Langford (2002) proved the exact **Performance Difference Lemma** linking two policies $\pi$ and $\tilde{\pi}$:

$$
J(\tilde{\pi}) - J(\pi) = \mathbb{E}_{\tau \sim \tilde{\pi}}\left[\sum_{t=0}^{\infty} \gamma^t A^{\pi}(s_t, a_t)\right] = \frac{1}{1-\gamma}\mathbb{E}_{s \sim d^{\tilde{\pi}}, a \sim \tilde{\pi}}\big[A^\pi(s, a)\big]
$$

Evaluating expectations under $\tilde{\pi}$ requires new samples. TRPO defines a **local surrogate** $L_{\pi_{\text{old}}}(\pi)$ using the old state visitation $d^{\pi_{\text{old}}}$ and **importance sampling** for actions:

$$
L_{\theta_{\text{old}}}(\theta) = \mathbb{E}_{s, a \sim \pi_{\theta_{\text{old}}}}\left[\frac{\pi_\theta(a \mid s)}{\pi_{\theta_{\text{old}}}(a \mid s)} A^{\pi_{\theta_{\text{old}}}}(s, a)\right]
$$

At $\theta = \theta_{\text{old}}$, both the value and first derivative match $J(\theta)$: $L_{\theta_{\text{old}}}(\theta_{\text{old}}) = J(\theta_{\text{old}})$ and $\nabla_\theta L_{\theta_{\text{old}}}(\theta)\big|_{\theta_{\text{old}}} = \nabla_\theta J(\theta)\big|_{\theta_{\text{old}}}$.

Schulman et al. (2015) proved the **Monotonic Improvement Bound**:

$$
J(\pi_{\text{new}}) \ge L_{\pi_{\text{old}}}(\pi_{\text{new}}) - C \cdot D_{\text{KL}}^{\max}(\pi_{\text{old}} \| \pi_{\text{new}}), \qquad C = \frac{4 \epsilon \gamma}{(1-\gamma)^2}
$$

Replacing the penalty with a hard constraint gives the **TRPO optimization problem**:

$$
\max_\theta \; \mathbb{E}_{s,a \sim \pi_{\theta_{\text{old}}}}\left[r_t(\theta) \hat{A}_t\right] \quad \text{subject to} \quad \bar{D}_{\text{KL}}(\theta_{\text{old}} \| \theta) \le \delta
$$

where $r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}$. Linearizing the objective $g^T (\theta - \theta_{\text{old}})$ and second-order expanding the KL constraint $\frac{1}{2}(\theta - \theta_{\text{old}})^T F (\theta - \theta_{\text{old}}) \le \delta$ yields the natural gradient step:

$$
\theta_{\text{new}} = \theta_{\text{old}} + \sqrt{\frac{2\delta}{g^T F^{-1} g}}\, F^{-1} g
$$

computed efficiently via **Conjugate Gradient** (solving $Fx = g$ using Hessian-vector products without forming $F$ explicitly) followed by a backtracking line search.

### 3.3 PPO-Clip Objective (Schulman et al., 2017)
PPO replaces the expensive Conjugate Gradient + Fisher matrix with a first-order **clipped surrogate objective**:

$$
L^{\text{CLIP}}(\theta) = \hat{\mathbb{E}}_t\Big[\min\Big(r_t(\theta)\hat{A}_t,\; \text{clip}\big(r_t(\theta),\, 1-\epsilon,\, 1+\epsilon\big)\hat{A}_t\Big)\Big]
$$

Why does the $\min$ work in both cases?
- **Case 1 ($\hat{A}_t > 0$, good action):** We want to increase $r_t(\theta)$, so $\pi_\theta(a_t \mid s_t)$ rises. Once $r_t(\theta) > 1 + \epsilon$, $\text{clip}(r_t, 1-\epsilon, 1+\epsilon)\hat{A}_t = (1+\epsilon)\hat{A}_t < r_t \hat{A}_t$. The $\min$ selects the flat ceiling $(1+\epsilon)\hat{A}_t$, whose gradient w.r.t. $\theta$ is **zero**! Thus PPO removes the incentive to push $\pi_\theta$ further above $(1+\epsilon)\pi_{\theta_{\text{old}}}$.
- **Case 2 ($\hat{A}_t < 0$, bad action):** We want to decrease $r_t(\theta)$. Once $r_t(\theta) < 1 - \epsilon$, $(1-\epsilon)\hat{A}_t > r_t \hat{A}_t$ (since $\hat{A}_t < 0$ flips inequality). Wait: let's check carefully! If $\hat{A}_t = -2$ and $r_t = 0.5$ with $\epsilon = 0.2$: $r_t \hat{A}_t = -1.0$, while $(1-\epsilon)\hat{A}_t = 0.8 \times (-2) = -1.6$. Then $\min(-1.0, -1.6) = -1.6 = (1-\epsilon)\hat{A}_t$, which is flat! Thus PPO removes the incentive to push $r_t$ below $1 - \epsilon$.
- **Unclipped on recovery:** If $r_t > 1+\epsilon$ while $\hat{A}_t < 0$ (policy made a bad action *too* likely), $r_t \hat{A}_t < (1+\epsilon)\hat{A}_t$, so $\min$ keeps $r_t \hat{A}_t$ active to pull the probability *back* toward the trust region.

The full PPO loss combines clipped policy surrogate, value loss, and entropy bonus:

$$
L^{\text{PPO}}(\theta, \phi) = L^{\text{CLIP}}(\theta) - c_1 L^{\text{VF}}(\phi) + c_2 \mathbb{E}_t\big[\mathcal{H}(\pi_\theta(\cdot \mid s_t))\big]
$$

---

## 4. Research Context & Landmark Papers

| Paper | Authors & Year | Key Contribution |
| :--- | :--- | :--- |
| **Natural Policy Gradient** | Kakade (2001) | Introduced Fisher Information metric $F^{-1}\nabla J$ for invariant policy updates. |
| **TRPO** | Schulman et al. (2015) | Proved monotonic improvement bound; used Conjugate Gradient + line search. |
| **A3C** | Mnih et al. (2016) | Asynchronous parallel workers decorrelated trajectories without replay buffers. |
| **GAE** | Schulman et al. (2016) | Unified TD($\lambda$) bias-variance control for policy gradient advantages. |
| **PPO** | Schulman et al. (2017) | First-order clipped ratio surrogate; became the workhorse of robotics & RLHF. |

---

## 5. Worked Numericals

### Numerical 1: Computing GAE Backward in $O(T)$
Suppose $\gamma = 0.99$, $\lambda = 0.95$, and a 3-step rollout yields rewards $r_1 = 1, r_2 = 0, r_3 = 2$, with critic values $V(s_0) = 1.0, V(s_1) = 1.5, V(s_2) = 1.2$, and terminal $V(s_3) = 0$ (episode ends at $t=3$). Compute $\delta_t$ and $\hat{A}_t^{\text{GAE}}$ for $t = 0, 1, 2$.

**Solution:**
1. Compute TD errors $\delta_t = r_{t+1} + \gamma V(s_{t+1}) - V(s_t)$:
   - $\delta_2 = 2 + 0.99(0) - 1.2 = 0.8000$
   - $\delta_1 = 0 + 0.99(1.2) - 1.5 = 1.188 - 1.5 = -0.3120$
   - $\delta_0 = 1 + 0.99(1.5) - 1.0 = 1.4850$
2. Compute GAE backwards using $\gamma\lambda = 0.99 \times 0.95 = 0.9405$:
   - $\hat{A}_2 = \delta_2 = 0.8000$
   - $\hat{A}_1 = \delta_1 + (\gamma\lambda)\hat{A}_2 = -0.3120 + 0.9405(0.8000) = -0.3120 + 0.7524 = 0.4404$
   - $\hat{A}_0 = \delta_0 + (\gamma\lambda)\hat{A}_1 = 1.4850 + 0.9405(0.4404) = 1.4850 + 0.4142 = 1.8992$

### Numerical 2: PPO Clipping Behavior
Let $\epsilon = 0.2$, so the clipping interval is $[0.8, 1.2]$. Evaluate $L^{\text{CLIP}}_t = \min(r_t \hat{A}_t, \text{clip}(r_t, 0.8, 1.2)\hat{A}_t)$ and whether $\nabla_\theta L^{\text{CLIP}}_t$ is zero or non-zero in three cases:
1. $r_t = 1.35, \hat{A}_t = +2.0$: $\text{clip}(1.35) = 1.2$. $\min(2.70, 2.40) = 2.40$ (clipped $\implies$ gradient is **zero**).
2. $r_t = 0.70, \hat{A}_t = -2.0$: $\text{clip}(0.70) = 0.8$. $\min(-1.40, -1.60) = -1.60$ (clipped $\implies$ gradient is **zero**).
3. $r_t = 1.35, \hat{A}_t = -2.0$: $\text{clip}(1.35) = 1.2$. $\min(-2.70, -2.40) = -2.70$ (**unclipped** $\implies$ gradient is **non-zero**, pulling $r_t$ back down).

---

### Numerical 3: 1-Step Advantage Actor-Critic (A2C) Policy & Critic Update

At state $s_t$, $\pi_\theta(a_t \mid s_t) = 0.5$, critic predicts $V_\phi(s_t) = 2.0$, reward $r_{t+1} = 3.0$, next value $V_\phi(s_{t+1}) = 1.0$, $\gamma = 0.9$. Compute TD error $\delta_t$ and the A2C policy gradient coefficient $\delta_t$.

**Solution:**

$$
\delta_t = r_{t+1} + \gamma V_\phi(s_{t+1}) - V_\phi(s_t) = 3.0 + 0.9(1.0) - 2.0 = \mathbf{1.9}
$$

The critic regresses $V_\phi(s_t)$ toward target $3.9$, while the actor pushes $\theta$ in direction $+1.9 \nabla_\theta \log \pi_\theta(a_t \mid s_t)$.

### Numerical 4: KL Divergence Penalty in TRPO / PPO-Penalty

Suppose at state $s$, $\pi_{\theta_{\text{old}}}(\cdot \mid s) = [0.5, 0.5]$ and updated $\pi_\theta(\cdot \mid s) = [0.8, 0.2]$. Compute $D_{\text{KL}}(\pi_{\theta_{\text{old}}} \| \pi_\theta)$ in nats.

**Solution:**

$$
D_{\text{KL}} = 0.5\ln\left(\frac{0.5}{0.8}\right) + 0.5\ln\left(\frac{0.5}{0.2}\right) = 0.5\ln(0.625) + 0.5\ln(2.5) \approx 0.5(-0.4700 + 0.9163) = \mathbf{0.2231\text{ nats}}
$$

---

## 6. Common Pitfalls & Summary Checklist

- **Pitfall 1 — Forgetting `done` mask in GAE:** At terminal transitions ($s_{t+1}$ is terminal), you must multiply $\gamma V(s_{t+1})$ and $(\gamma\lambda)\hat{A}_{t+1}$ by $(1 - \text{done}_t)$, otherwise advantages bleed across episode boundaries.
- **Pitfall 2 — Advantage Normalization Scope:** Normalize advantages per mini-batch (or per rollout buffer) $\tilde{A} = \frac{\hat{A} - \mu}{\sigma + 10^{-8}}$, *never* before computing value targets $V^{\text{target}}_t = \hat{A}_t + V_{\phi_{\text{old}}}(s_t)$.
- **Pitfall 3 — Multiple Epochs on Stale Data:** PPO reuses a rollout for $K$ epochs (typically $K=3\text{--}10$); too many epochs without an early-stopping KL threshold still overfits the batch.

**Checklist:**
- [ ] Derive $\hat{A}_t^{\text{GAE}} = \sum_{l=0}^\infty (\gamma\lambda)^l \delta_{t+l}^V$ and its $O(T)$ backward recursion.
- [ ] Explain why $\mathbb{E}[\delta_t \mid s_t, a_t] = A^\pi(s_t, a_t)$.
- [ ] Analyze all 4 quadrants of $(r_t, \hat{A}_t)$ in PPO-Clip.
- [ ] Run [week10_ppo_gae_pytorch.py](week10_ppo_gae_pytorch.py) to verify GAE and PPO training on CartPole/synthetic rollouts.
