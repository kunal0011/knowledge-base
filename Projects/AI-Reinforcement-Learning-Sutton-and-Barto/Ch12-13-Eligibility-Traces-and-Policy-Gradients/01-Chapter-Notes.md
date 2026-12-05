# Chapters 12–13: Eligibility Traces & Policy Gradient Methods

> **Reference:** Sutton & Barto, *RL*, Ch. 12–13  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch12_13_policy_grad.py](ch12_13_policy_grad.py)

---

## 1. Eligibility Traces & $\lambda$-Return (Chapter 12)

The **$\lambda$-return** averages *all* $n$-step returns with geometric weights $(1 - \lambda)\lambda^{n-1}$:

$$
G_t^\lambda = (1 - \lambda) \sum_{n=1}^\infty \lambda^{n-1} G_{t:t+n}
$$

**Backward View (Eligibility Traces):** Maintain trace $z_t = \gamma \lambda z_{t-1} + \nabla \hat{v}(S_t, w_t)$ and update $w_{t+1} = w_t + \alpha \delta_t z_t$ online! ($\lambda = 0$ is TD(0); $\lambda = 1$ is MC!)

---

## 2. The Policy Gradient Theorem, REINFORCE & Actor–Critic (Chapter 13)

Instead of learning $Q(s, a)$ and taking $\arg\max_a$, parameterize the policy $\pi_\theta(a \mid s)$ directly (great for continuous actions and stochastic policies!).

### The Policy Gradient Theorem (Log-Derivative Trick!)

$$
\nabla_\theta J(\theta) \propto \sum_s \mu(s) \sum_a q_\pi(s, a) \nabla_\theta \pi_\theta(a \mid s) = \mathbb{E}_\pi\!\left[ G_t \, \nabla_\theta \ln \pi_\theta(A_t \mid S_t) \right]
$$

1. **REINFORCE with Baseline:** Subtract a state-dependent baseline $b(S_t)$ (e.g. $V_w(S_t)$) to slash variance **with zero bias**:

$$
\theta_{t+1} = \theta_t + \alpha (G_t - b(S_t)) \nabla_\theta \ln \pi_\theta(A_t \mid S_t)
$$

2. **One-Step Actor–Critic:** Replace Monte Carlo return $G_t - b(S_t)$ with the TD error (advantage estimate) $\delta_t = R_{t+1} + \gamma \hat{v}(S_{t+1}, w) - \hat{v}(S_t, w)$!
   - **Bridge to PPO & GRPO:** PPO clips the probability ratio $\frac{\pi_\theta(a|s)}{\pi_{\text{old}}(a|s)}$ with GAE($\lambda$); **GRPO** drops the critic $V_w$ and uses the **group-mean baseline** $\frac{r_i - \bar{r}}{\text{std}(r)}$!

---

## 3. Step-by-Step "Trivial" Details Explained

- **Why does subtracting a baseline $b(S_t)$ add ZERO bias to $\nabla_\theta J(\theta)$?**
  Compute $\sum_a b(s) \nabla_\theta \pi_\theta(a \mid s) = b(s) \nabla_\theta \underbrace{\sum_a \pi_\theta(a \mid s)}_{= 1} = b(s) \nabla_\theta (1) = 0$! Because probabilities always sum to $1$, shifting advantages by any function of $s$ alone has expectation $0$!
