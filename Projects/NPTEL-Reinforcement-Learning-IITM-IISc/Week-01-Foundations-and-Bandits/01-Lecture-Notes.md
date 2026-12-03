# Week 01: RL Foundations, Multi-Armed Bandits & Exploration-Exploitation

> **Navigation:** [Course Home](../README.md) | [Week 01 Quiz & Solutions](./02-Weekly-Quiz-and-Solutions.md) | [PyTorch Lab](./week01_bandits_pytorch.py)

---

## Lecture 1.1: What Makes Reinforcement Learning Different?

Imagine learning to ride a bicycle. Nobody gives you a labeled dataset of `(angle = 3.2°, steer = -1.5°)` pairs (that would be **Supervised Learning**). Nor are you just clustering bicycle positions without feedback (that would be **Unsupervised Learning**). Instead, you try steering, feel whether you wobble or stay upright, and adjust based on **evaluative scalar feedback** (a reward).

### The Agent–Environment Interaction Loop
At every discrete time step $t = 0, 1, 2, \dots$:
1. The **Agent** observes the environment's state $S_t \in \mathcal{S}$.
2. Based on $S_t$, the agent selects an action $A_t \in \mathcal{A}$.
3. The **Environment** transitions to a new state $S_{t+1}$ and emits a scalar **Reward** $R_{t+1} \in \mathbb{R}$.

> [!IMPORTANT]
> **Two Defining Challenges of RL:**
> 1. **Evaluative vs. Instructive Feedback:** The reward $R_{t+1}$ tells you *how good* your chosen action $A_t$ was—it does **not** tell you what the *best* action would have been. You must **explore** to find out!
> 2. **Delayed Consequences (Credit Assignment):** In full RL (Week 2+), an action taken now may only yield reward 50 steps later. In **Week 1**, we isolate Challenge #1 by studying **Non-Associative Bandits** (single state, immediate reward).

---

## Lecture 1.2: The $K$-Armed Bandit & Incremental Value Estimation

### 1. Problem Setup
You stand in front of $K$ slot machines ("one-armed bandits"). Each arm $a \in \{1, 2, \dots, K\}$ has an **unknown** reward distribution $P(r \mid a)$ with true expected reward:

$$
q_*(a) \triangleq \mathbb{E}[R_t \mid A_t = a]
$$

Let the optimal action and optimal value be:

$$
a^* = \arg\max_{a \in \mathcal{A}} q_*(a), \qquad q^* = q_*(a^*) = \max_{a \in \mathcal{A}} q_*(a)
$$

### 2. Sample-Average Estimator & Constant-Memory Incremental Update
If arm $a$ has been pulled $n$ times with rewards $R_1, R_2, \dots, R_n$, its sample-average estimate before the $(n+1)$-th pull is:

$$
Q_{n+1} = \frac{1}{n} \sum_{i=1}^n R_i
$$

**Derivation of Incremental Update (Zero History Storage):**

$$
\begin{aligned}
Q_{n+1} &= \frac{1}{n} \left( R_n + \sum_{i=1}^{n-1} R_i \right) \\
&= \frac{1}{n} \left( R_n + (n - 1) Q_n \right) \\
&= \frac{1}{n} \left( R_n + n Q_n - Q_n \right) \\
&= \mathbf{Q_n + \frac{1}{n} \big(R_n - Q_n\big)}
\end{aligned}
$$

This follows the universal RL update template:

$$
\text{NewEstimate} \leftarrow \text{OldEstimate} + \alpha_n \cdot \big(\text{Target} - \text{OldEstimate}\big)
$$

where $(R_n - Q_n)$ is the **prediction error** and $\alpha_n = \frac{1}{n}$ is the **step size**.

### 3. Non-Stationary Bandits (Exponential Recency-Weighted Average)
What if the slot machine payouts drift over time? With $\alpha_n = \frac{1}{n}$, as $n \to \infty$, $\alpha_n \to 0$, so the agent becomes blind to changes!
Instead, use a **constant step size** $\alpha \in (0, 1]$:

$$
Q_{n+1} = Q_n + \alpha(R_n - Q_n) = (1 - \alpha)^n Q_1 + \sum_{i=1}^n \alpha (1 - \alpha)^{n - i} R_i
$$

Because $\sum_{i=1}^n \alpha(1 - \alpha)^{n-i} + (1 - \alpha)^n = 1$, this is a valid weighted average where older rewards decay **exponentially** at rate $(1 - \alpha)$.

---

## Lecture 1.3: $\epsilon$-Greedy, Optimistic Initialization & Regret

### 1. $\epsilon$-Greedy Action Selection

$$
A_t = \begin{cases} \arg\max_a Q_t(a) & \text{with probability } 1 - \epsilon \quad (\text{Exploit}) \\ \text{UniformRandom}(\mathcal{A}) & \text{with probability } \epsilon \quad (\text{Explore}) \end{cases}
$$

- **Optimistic Initial Values:** Initialize $Q_1(a) = +5$ (above true rewards). Every untried arm looks promising, forcing systematic early exploration even with $\epsilon = 0$! *(Limitation: only helps at the very beginning; fails in non-stationary settings.)*

### 2. Regret & The Lai–Robbins Lower Bound
Define the **suboptimality gap** of arm $a$ as $\Delta_a \triangleq q^* - q_*(a) \ge 0$.
The **expected cumulative regret** after $T$ steps is:

$$
L_T \triangleq \mathbb{E}\left[ \sum_{t=1}^T \big(q^* - q_*(A_t)\big) \right] = \sum_{a=1}^K \Delta_a \, \mathbb{E}[N_T(a)]
$$

> [!IMPORTANT]
> **Theorem (Lai & Robbins, 1985):** For any consistent bandit algorithm, expected regret grows at least logarithmically:
>

$$
\liminf_{T \to \infty} \frac{L_T}{\ln T} \ge \sum_{a : \Delta_a > 0} \frac{\Delta_a}{D_{\text{KL}}(p_a \parallel p^*)}
$$

> - **Constant $\epsilon$-Greedy** suffers **linear regret $\Omega(T)$** because it keeps pulling suboptimal arms with probability $\frac{\epsilon}{K}$ forever.
> - **UCB1 & Thompson Sampling** achieve optimal **$O(\log T)$** regret!

---

## Lecture 1.4: UCB1 Derived from First Principles (Hoeffding's Inequality)

**Idea ("Optimism in the Face of Uncertainty"):** Pick the arm with the highest **upper confidence bound** $Q_t(a) + U_t(a)$.

### First-Principles Proof
Suppose rewards $R_{a,1}, \dots, R_{a, N_t(a)} \in [0, 1]$ are i.i.d. with mean $q_*(a)$. By **Hoeffding's Inequality**:

$$
\mathbb{P}\Big( q_*(a) - Q_t(a) > U_t(a) \Big) \le \exp\!\left( -2 N_t(a) U_t(a)^2 \right)
$$

Set the failure probability to decay rapidly with time $t$ as $p = t^{-4}$:

$$
\exp\!\left( -2 N_t(a) U_t(a)^2 \right) = t^{-4} \implies -2 N_t(a) U_t(a)^2 = -4 \ln t \implies U_t(a) = \sqrt{\frac{2 \ln t}{N_t(a)}}
$$

Thus, the **UCB1 Selection Rule** (Auer et al., 2002) is:

$$
A_t = \arg\max_{a \in \mathcal{A}} \left[ Q_t(a) + c \sqrt{\frac{\ln t}{N_t(a)}} \right] \qquad (\text{theoretically } c = \sqrt{2})
$$

- If $N_t(a) = 0$, arm $a$ has infinite bonus and is pulled first.
- As $t$ grows, the $\ln t$ numerator ensures even rarely pulled arms are eventually re-checked, while $N_t(a)$ in the denominator shrinks the uncertainty of well-tested arms.

---

## Lecture 1.5: Thompson Sampling & Gradient Bandits

### 1. Thompson Sampling (Bayesian Conjugate Posterior)
Instead of a point estimate $Q_t(a)$, maintain a **posterior belief distribution** over $q_*(a)$.
For **Bernoulli rewards** $R_t \in \{0, 1\}$, place a conjugate **Beta prior** $\text{Beta}(\alpha_a, \beta_a)$ (start with uniform $\alpha_a = 1, \beta_a = 1$).
After observing reward $r \in \{0, 1\}$ on arm $a$:

$$
\alpha_a \leftarrow \alpha_a + r, \qquad \beta_a \leftarrow \beta_a + (1 - r)
$$

At each step $t$: sample $\tilde{\theta}_a \sim \text{Beta}(\alpha_a, \beta_a)$ for every arm $a$, and pick $A_t = \arg\max_a \tilde{\theta}_a$.

### 2. Gradient Bandits (Softmax Preferences + Baseline)
Maintain numerical preferences $H_t(a) \in \mathbb{R}$ (not value estimates!) and sample via Softmax:

$$
\pi_t(a) = \frac{e^{H_t(a)}}{\sum_{b=1}^K e^{H_t(b)}}
$$

Using stochastic gradient ascent on $\mathbb{E}[R_t]$ with baseline $\bar{R}_t$ (running average of all rewards):

$$
H_{t+1}(A_t) = H_t(A_t) + \alpha (R_t - \bar{R}_t)(1 - \pi_t(A_t))
$$

$$
H_{t+1}(a) = H_t(a) - \alpha (R_t - \bar{R}_t)\pi_t(a) \qquad \forall a \ne A_t
$$

---

## Worked Numericals (Step-by-Step)

### Numerical 1: Incremental Sample-Average vs. Constant Step Size
An arm is pulled 4 times with rewards $R_1 = 2, R_2 = 6, R_3 = 4, R_4 = 12$. Initial estimate $Q_1 = 0$.
- **Sample-average ($\alpha_n = 1/n$):**
  - $Q_2 = 0 + \frac{1}{1}(2 - 0) = 2.0$
  - $Q_3 = 2.0 + \frac{1}{2}(6 - 2.0) = 4.0$
  - $Q_4 = 4.0 + \frac{1}{3}(4 - 4.0) = 4.0$
  - $Q_5 = 4.0 + \frac{1}{4}(12 - 4.0) = \mathbf{6.0}$ *(exact mean $(2+6+4+12)/4 = 6.0$)*
- **Constant step size ($\alpha = 0.5$):**
  - $Q_2 = 0 + 0.5(2 - 0) = 1.0$
  - $Q_3 = 1.0 + 0.5(6 - 1.0) = 3.5$
  - $Q_4 = 3.5 + 0.5(4 - 3.5) = 3.75$
  - $Q_5 = 3.75 + 0.5(12 - 3.75) = \mathbf{7.875}$ *(heavier weight on recent reward $12$!)*

### Numerical 2: UCB1 Arm Selection at Step $t = 10$
In a 3-armed bandit at $t = 10$ ($\ln 10 \approx 2.3026$), with $c = \sqrt{2}$:
- Arm 1: $Q(1) = 0.70$, $N(1) = 5$
- Arm 2: $Q(2) = 0.60$, $N(2) = 1$
- Arm 3: $Q(3) = 0.40$, $N(3) = 3$

Compute $\text{UCB}(a) = Q(a) + \sqrt{\frac{2 \ln 10}{N(a)}} = Q(a) + \sqrt{\frac{4.6052}{N(a)}}$:
- Arm 1: $0.70 + \sqrt{4.6052 / 5} = 0.70 + \sqrt{0.9210} = 0.70 + 0.9597 = 1.6597$
- Arm 2: $0.60 + \sqrt{4.6052 / 1} = 0.60 + 2.1460 = \mathbf{2.7460}$ $\leftarrow$ **Selected!**
- Arm 3: $0.40 + \sqrt{4.6052 / 3} = 0.40 + 1.2390 = 1.6390$
Even though Arm 1 has the highest empirical mean ($0.70$), UCB1 picks **Arm 2** because $N(2) = 1$ gives it the highest uncertainty bonus!

### Numerical 3: Beta–Bernoulli Posterior Update (Thompson Sampling)
Arm $a$ starts with prior $\text{Beta}(\alpha=1, \beta=1)$. It is pulled 5 times observing rewards `[1, 0, 1, 1, 0]`.
- Successes = $3$, Failures = $2$.
- Posterior: $\text{Beta}(1 + 3,\ 1 + 2) = \mathbf{\text{Beta}(4, 3)}$.
- Posterior Mean: $\frac{\alpha}{\alpha + \beta} = \frac{4}{7} \approx \mathbf{0.5714}$.
- Posterior Variance: $\frac{\alpha \beta}{(\alpha+\beta)^2(\alpha+\beta+1)} = \frac{12}{49 \times 8} = \frac{12}{392} \approx \mathbf{0.0306}$.

### Numerical 4: Gradient Bandit Update
2-armed bandit with $H_1(1) = 0, H_1(2) = 0$, $\alpha = 0.1$, baseline $\bar{R}_1 = 2.0$.
- Softmax probabilities: $\pi_1(1) = \pi_1(2) = \frac{e^0}{e^0 + e^0} = 0.5$.
- Agent picks $A_1 = 1$ and receives $R_1 = 4.0$ ($R_1 - \bar{R}_1 = +2.0$).
- Update selected arm $1$: $H_2(1) = 0 + 0.1(2.0)(1 - 0.5) = \mathbf{+0.10}$.
- Update unselected arm $2$: $H_2(2) = 0 - 0.1(2.0)(0.5) = \mathbf{-0.10}$.
- New probabilities: $\pi_2(1) = \frac{e^{0.1}}{e^{0.1} + e^{-0.1}} \approx \mathbf{0.5498}$, $\pi_2(2) \approx \mathbf{0.4502}$.

### Numerical 5: Bandit Regret Calculation Over $T = 100$ Steps

A 2-armed bandit has true mean rewards $\mu_1 = 0.8$ and $\mu_2 = 0.5$. An $\epsilon$-greedy agent ($\epsilon = 0.1$) pulls Arm 1 $85$ times and Arm 2 $15$ times over $T = 100$ steps. Compute the expected cumulative regret $\mathbb{E}[\text{Regret}(100)]$.

**Solution:**
1. Optimal arm is Arm 1 with $\mu^* = 0.8$. Suboptimality gaps are $\Delta_1 = 0$ and $\Delta_2 = 0.8 - 0.5 = 0.3$.
2. Expected regret:

$$
\mathbb{E}[\text{Regret}(100)] = \Delta_2 \cdot \mathbb{E}[N_{100}(2)] = 0.3 \times 15 = \mathbf{4.5}
$$
