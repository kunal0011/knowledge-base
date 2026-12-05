# Week 08: Deep Q-Networks (DQN) & The Rainbow Suite

> **Navigation:** [← Week 07](../Week-07-Function-Approx-and-Deadly-Triad/01-Lecture-Notes.md) | [Course Home](../README.md) | [Week 08 Quiz & Solutions](./02-Weekly-Quiz-and-Solutions.md) | [PyTorch Lab](./week08_dqn_pytorch.py)

---

## 1. Intuition & Motivation: Why Naive Neural Q-Learning Explodes

Week 7 taught us the **Deadly Triad**: combining **Non-Linear Neural Networks + Bootstrapping + Off-Policy Q-Learning** causes catastrophic divergence! Specifically, two pathologies break naive deep Q-learning:
1. **Correlated Sequential Samples:** Consecutive Atari frames $(s_t, s_{t+1}, s_{t+2})$ are nearly identical; SGD assumes i.i.d. mini-batches, so the network overfits to the current local trajectory and forgets everything else (**catastrophic forgetting**).
2. **Moving Targets (Chasing Your Own Tail):** In supervised learning, target $y$ is fixed. In Q-Learning, $y = r + \gamma \max_{a'} Q(s', a'; \theta)$ moves on *every* gradient update to $\theta$, creating violent oscillations!

---

## 2. Key Idea & DQN Stabilizers (Mnih et al., *Nature* 2015)

1. **Experience Replay Buffer $\mathcal{D}$:** Store transitions $(s, a, r, s', \text{done})$ in a circular buffer (capacity $\sim 10^6$) and sample random mini-batches—breaking temporal correlation and reusing each experience multiple times.
2. **Target Network $\theta^-$:** Freeze a separate copy $\theta^-$ (synced every $C$ steps, or via Polyak $\theta^- \leftarrow \tau\theta + (1-\tau)\theta^-$):

$$
y_i = r_i + \gamma (1 - \text{done}_i) \max_{a'} Q(s'_i, a'; \theta^-), \qquad \mathcal{L}(\theta) = \mathbb{E}_{(s,a,r,s')\sim\mathcal{D}}\Big[\mathcal{L}_{\text{Huber}}\big(y_i - Q(s_i, a_i; \theta)\big)\Big]
$$

---

## 3. The Rainbow Extensions (Hessel et al., 2018)

1. **Double DQN (van Hasselt et al., 2016):** Standard DQN's $\max_{a'} Q(s', a'; \theta^-)$ still suffers maximization bias. Double DQN decouples selection ($\theta$) from evaluation ($\theta^-$):

$$
y_i^{\text{DDQN}} = r_i + \gamma (1 - \text{done}_i)\, Q\Big(s'_i,\ \arg\max_{a'} Q(s'_i, a'; \theta);\ \theta^-\Big)
$$

2. **Dueling DQN (Wang et al., 2016):** Separates state value $V(s)$ from action advantage $A(s, a)$. To solve **identifiability** ($V+c, A-c$ yields same $Q$), subtract the mean advantage:

$$
Q(s, a) = V(s) + \left(A(s, a) - \frac{1}{|\mathcal{A}|}\sum_{a'} A(s, a')\right)
$$

3. **Prioritized Experience Replay (PER — Schaul et al., 2016):** Sample transitions with large TD errors $|\delta_i|$ more often: $P(i) = \frac{p_i^\alpha}{\sum_k p_k^\alpha}$ ($p_i = |\delta_i| + \epsilon$), and correct the resulting sampling bias with **Importance Sampling weights** $w_i = \left(\frac{1}{N \cdot P(i)}\right)^\beta$ (normalized by $\max_j w_j$).
4. **Multi-Step Returns ($n$-step DQN), Distributional RL (C51 — Bellemare et al., 2017) & NoisyNets:** Combining all 6 orthogonal improvements yields **Rainbow**, dramatically outperforming every individual component on Atari-57.

---

## 4. Worked Numericals (Step-by-Step)

### Numerical 1: DQN vs. Double DQN Target
In $s'$ ($\gamma = 0.9, r = 1.0, \text{done} = 0$): $Q_{\text{online}}(s') = [5.0, 4.0]$ ($\arg\max = a_0$), $Q_{\text{target}}(s') = [3.0, 6.0]$.
- **Standard DQN:** $1.0 + 0.9 \max(3.0, 6.0) = \mathbf{6.4}$.
- **Double DQN:** $1.0 + 0.9 \cdot Q_{\text{target}}(s', a_0) = 1.0 + 0.9(3.0) = \mathbf{3.7}$.

### Numerical 2: Dueling Q & PER Weight
- **Dueling:** $V(s) = 5.0$, $A(s, \cdot) = [6.0, 2.0, 1.0] \implies \bar{A} = 3.0 \implies Q(s, \cdot) = 5.0 + [3.0, -1.0, -2.0] = \mathbf{[8.0, 4.0, 3.0]}$.
- **PER:** $N = 3$, $p = [4, 1, 1]$, $\alpha = 1.0, \beta = 0.5 \implies P(0) = 4/6 = 2/3 \implies w_0 = (3 \times \frac{2}{3})^{-0.5} = 2^{-0.5} \approx \mathbf{0.7071}$.

### Numerical 3: Huber (Smooth L1) Loss vs. MSE on an Outlier TD Error

Suppose TD error is $\delta = 5.0$ and Huber threshold is $\kappa = 1.0$. Compare $\mathcal{L}_{\text{MSE}}(\delta) = \frac{1}{2}\delta^2$ vs. $\mathcal{L}_{\text{Huber}}(\delta)$ and their gradient magnitudes.

**Solution:**
- **MSE:** $\mathcal{L}_{\text{MSE}}(5) = \frac{1}{2}(25) = 12.5$, gradient $= 5.0$.
- **Huber ($|\delta| > \kappa$):** $\mathcal{L}_{\text{Huber}}(5) = \kappa(|\delta| - \frac{1}{2}\kappa) = 1.0(5.0 - 0.5) = \mathbf{4.5}$, gradient clipped to $\text{sign}(\delta)\kappa = \mathbf{1.0}$!

### Numerical 4: Prioritized Experience Replay (PER) Sampling Probability

A replay buffer has 3 transitions with priorities $p = [4, 1, 1]$ and exponent $\alpha = 0.5$. Compute the sampling probability $P(i)$ for each transition.

**Solution:**
- $p_1^{0.5} = 2$, $p_2^{0.5} = 1$, $p_3^{0.5} = 1$. Sum $= 2 + 1 + 1 = 4$.
- Probabilities: $P(1) = \frac{2}{4} = \mathbf{0.50}$, $P(2) = \frac{1}{4} = \mathbf{0.25}$, $P(3) = \frac{1}{4} = \mathbf{0.25}$.
