# Week 09: Policy Gradient Theorem, REINFORCE & Variance Reduction

> **Navigation:** [← Week 08](../Week-08-Deep-Q-Networks-and-Rainbow/01-Lecture-Notes.md) | [Course Home](../README.md) | [Week 09 Quiz & Solutions](./02-Weekly-Quiz-and-Solutions.md) | [PyTorch Lab](./week09_reinforce_pytorch.py)

---

## 1. Intuition & Motivation: Learning Policies Directly

Value-based methods (DQN) learn $Q(s, a)$ and take $\arg\max_a Q(s, a)$. This fails when:
1. **Actions are continuous** (e.g., 7-DOF robot joint torques—taking $\max_a$ over $\mathbb{R}^7$ requires solving an optimization problem at every step!).
2. **The optimal policy is stochastic** (e.g., Rock–Paper–Scissors or partially observable aliasing states).

**Policy Gradient** methods parameterize $\pi_\theta(a \mid s)$ directly and perform **gradient ascent** on expected return $J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}[R(\tau)]$.

---

## 2. Rigorous Derivation: The Policy Gradient Theorem (Sutton et al., 1999)

Let $\tau = (s_0, a_0, r_1, \dots, s_T)$ be a trajectory with probability $P(\tau; \theta) = \rho_0(s_0)\prod_{t=0}^{T-1} \mathcal{P}(s_{t+1} \mid s_t, a_t) \pi_\theta(a_t \mid s_t)$.
Using the **Score Function (Log-Derivative) Identity** $\nabla_\theta P(\tau; \theta) = P(\tau; \theta) \nabla_\theta \log P(\tau; \theta)$:

$$
\nabla_\theta J(\theta) = \sum_\tau \nabla_\theta P(\tau; \theta)\, R(\tau) = \sum_\tau P(\tau; \theta) \big(\nabla_\theta \log P(\tau; \theta)\big) R(\tau) = \mathbb{E}_{\tau \sim \pi_\theta}\big[R(\tau)\nabla_\theta \log P(\tau; \theta)\big]
$$

Now take $\log P(\tau; \theta)$:

$$
\log P(\tau; \theta) = \log \rho_0(s_0) + \sum_{t=0}^{T-1} \Big[\log \mathcal{P}(s_{t+1} \mid s_t, a_t) + \log \pi_\theta(a_t \mid s_t)\Big]
$$

Differentiating w.r.t. $\theta$, both $\rho_0(s_0)$ and the **unknown environment dynamics $\mathcal{P}$ vanish completely** because they do not depend on $\theta$!

$$
\nabla_\theta \log P(\tau; \theta) = \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t)
$$

### Causality (Reward-to-Go) & Unbiased Baseline Subtraction
1. **Causality:** Action $a_t$ cannot affect past rewards $r_1, \dots, r_t$, so we replace $R(\tau)$ with **reward-to-go** $G_t = \sum_{k=t}^{T-1} \gamma^{k-t} r_{k+1}$.
2. **Baseline $b(s_t)$:** Subtracting *any* state-only function $b(s_t)$ adds **zero bias** because:

$$
\mathbb{E}_{a_t \sim \pi_\theta}\big[b(s_t) \nabla_\theta \log \pi_\theta(a_t \mid s_t)\big] = b(s_t) \sum_a \pi_\theta(a \mid s_t) \frac{\nabla_\theta \pi_\theta(a \mid s_t)}{\pi_\theta(a \mid s_t)} = b(s_t) \nabla_\theta \underbrace{\sum_a \pi_\theta(a \mid s_t)}_{= 1} = \mathbf{0}
$$

Thus, the **REINFORCE with Baseline** gradient estimator is:

$$
\nabla_\theta J(\theta) = \mathbb{E}_{\pi_\theta}\left[ \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t)\, \big(G_t - b(s_t)\big) \right]
$$

---

## 3. Worked Numerical: Softmax Policy Gradient Step
2-action softmax policy with logits $\theta = [0, 0]$ ($\pi(a_0) = \pi(a_1) = 0.5$). Action $a_0$ is selected with $G_t - b(s_t) = +6.0$ and $\alpha = 0.1$:
1. For softmax, $\nabla_\theta \log \pi_\theta(a_0) = \mathbf{e}_{a_0} - \pi_\theta = [1 - 0.5,\ 0 - 0.5]^T = [0.5, -0.5]^T$.
2. Gradient ascent step: $\theta_{\text{new}} = [0, 0]^T + 0.1(6.0)[0.5, -0.5]^T = \mathbf{[+0.3, -0.3]^T}$.
*(Action $a_0$'s probability rises from $0.5$ to $\frac{e^{0.3}}{e^{0.3}+e^{-0.3}} \approx 0.6457$!)*

### Numerical 2: Entropy Bonus Calculation

Suppose $\pi_\theta(\cdot \mid s) = [0.8, 0.2]$. Compute the Shannon entropy $\mathcal{H}(\pi_\theta(\cdot \mid s))$ in nats, and verify why adding $+c \mathcal{H}$ discourages premature deterministic collapse.

**Solution:**

$$
\mathcal{H}(\pi_\theta) = -\big(0.8\ln(0.8) + 0.2\ln(0.2)\big) \approx -\big(0.8(-0.2231) + 0.2(-1.6094)\big) = 0.1785 + 0.3219 = \mathbf{0.5004\text{ nats}}
$$

(Maximum for 2 actions is $\ln 2 \approx 0.6931$ at $[0.5, 0.5]$, whereas deterministic $[1, 0]$ has $\mathcal{H} = 0$.)

### Numerical 3: Variance Reduction via Optimal Baseline

In a 1-step bandit with 2 equally likely actions ($\pi = [0.5, 0.5]$) yielding returns $G(a_1) = 102, G(a_2) = 98$, compare the variance of the REINFORCE score term $(G - b)\nabla_\theta \log \pi_\theta$ without baseline ($b=0$) vs. with baseline $b = 100$.

**Solution:**
For $b = 0$: magnitude is $\sim 100 \times |\nabla \log \pi| \implies$ variance $\propto 100^2 = 10{,}000$.
For $b = 100$: $(G - b) = \pm 2 \implies$ variance $\propto 2^2 = 4$ (a **$2{,}500\times$ variance reduction** with zero bias!).
