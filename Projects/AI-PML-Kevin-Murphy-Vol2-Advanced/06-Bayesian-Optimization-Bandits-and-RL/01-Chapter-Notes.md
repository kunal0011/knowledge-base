# Module 06: Bayesian Optimization, Bandits (Thompson Sampling & UCB), and Reinforcement Learning

| Attribute | Details |
| :--- | :--- |
| **Module** | [Vol. 2 Index](../README.md) |
| **Book Chapters** | Kevin P. Murphy, *Probabilistic Machine Learning: Advanced Topics* (Vol. 2, MIT Press, 2023), Part V (Ch. 33–35) |
| **Prerequisites** | [Module 01: VI & Laplace](../01-Variational-Inference-and-CAVI/01-Chapter-Notes.md), [Reinforcement Learning](../../AI-Reinforcement-Learning-Sutton-and-Barto/README.md) |
| **Companion Lab** | [mod06_bayesopt_rl_pytorch.py](mod06_bayesopt_rl_pytorch.py) |
| **Quiz & Solutions** | [02-Quiz-and-Solutions.md](02-Quiz-and-Solutions.md) |
| **Key Concepts** | Gaussian Process Surrogate, Expected Improvement (EI), GP-UCB, Thompson Sampling, Control as Inference, Maximum Entropy RL (SAC) |

---

## 1. Chapter Overview & Visual Architecture

Part V of Murphy Vol. 2 closes the loop between **uncertainty modeling** and **sequential action selection**. Bayesian Optimization uses a Gaussian Process surrogate and acquisition functions (EI, GP-UCB) to optimize expensive black-box functions in a handful of queries; Bandits use posterior uncertainty for provably sublinear regret; and Control as Inference casts Maximum Entropy RL (such as Soft Actor-Critic) as exact Variational Inference over optimal trajectories.

```mermaid
flowchart LR
    Data["Observed Queries (x_i, y_i)"] --> GP["Fit GP Surrogate: mu(x), sigma(x)"]
    GP --> Acq["Maximize Acquisition alpha(x) (EI / GP-UCB)"]
    Acq --> Query["Evaluate Expensive Black-Box f(x_next)"]
    Query --> Data
```

---

## 2. Beginner Intuition ("Why This Exists")

1. **Bayesian Optimization (BayesOpt):** When evaluating $f(\mathbf{x})$ costs hours of GPU training or wet-lab chemistry experiments, we cannot afford grid search or 10,000 gradient descent steps. We fit a **Gaussian Process** surrogate to all past queries and pick the next $\mathbf{x}_{t+1}$ maximizing an **Acquisition Function** (Expected Improvement, GP-UCB, Knowledge Gradient).
2. **Multi-Armed & Contextual Bandits:** Use **posterior uncertainty** (Thompson Sampling, UCB) to balance exploration vs. exploitation with provable $\tilde{O}(\sqrt{T})$ regret.
3. **Reinforcement Learning as Probabilistic Inference:** Unifies MDPs and Variational Inference (**Control as Inference**), showing that **Soft Actor-Critic (SAC)** and **Maximum Entropy RL** are exact variational approximations to conditioning on optimal trajectories.

---

## 3. Core Mathematics & Derivations

### 3.1 Exact Derivation of Expected Improvement (EI, Chapter 34)

Given $N$ past observations, best observation so far $f^+ = \max_{i \le t} f(\mathbf{x}_i)$, and GP posterior $f(\mathbf{x}) \sim \mathcal{N}(\mu(\mathbf{x}), \sigma^2(\mathbf{x}))$ at candidate $\mathbf{x} \in \mathbb{R}^D$, define the improvement random variable $I(\mathbf{x}) = \max\big(0,\; f(\mathbf{x}) - f^+\big)$.
Write $f(\mathbf{x}) = \mu + \sigma Z$ where $Z \sim \mathcal{N}(0, 1)$, and let $z_0 = \frac{\mu - f^+}{\sigma}$. Then $I(\mathbf{x}) > 0 \iff Z > -z_0$:

$$
\begin{aligned}
\text{EI}(\mathbf{x}) &= \int_{-z_0}^{\infty} (\mu + \sigma z - f^+) \phi(z)\, dz \\
&= (\mu - f^+) \int_{-z_0}^{\infty} \phi(z)\, dz + \sigma \int_{-z_0}^{\infty} z \phi(z)\, dz
\end{aligned}
$$

Using $\int_{-z_0}^\infty \phi(z)\, dz = 1 - \Phi(-z_0) = \Phi(z_0)$ and $\frac{d}{dz}\phi(z) = -z\phi(z) \implies \int_{-z_0}^\infty z\phi(z)\, dz = [-\phi(z)]_{-z_0}^\infty = \phi(-z_0) = \phi(z_0)$:

$$
\text{EI}(\mathbf{x}) = \underbrace{\big(\mu(\mathbf{x}) - f^+\big)\Phi(z_0)}_{\text{Exploitation (high mean)}} + \underbrace{\sigma(\mathbf{x})\phi(z_0)}_{\text{Exploration (high uncertainty)}}
$$

### 3.2 GP-UCB & Information-Theoretic Acquisitions

- **GP-UCB (Srinivas et al., 2010):** $\alpha_{\text{UCB}}(\mathbf{x}) = \mu(\mathbf{x}) + \sqrt{\beta_t}\,\sigma(\mathbf{x})$, achieving sublinear cumulative regret $\tilde{O}(\sqrt{T \gamma_T})$ governed by the kernel's **maximum information gain** $\gamma_T$.
- **Max-Value Entropy Search (MES):** Chooses $\mathbf{x}$ maximizing Mutual Information $I\big(f(\mathbf{x});\, f^*\big)$ with the unknown global maximum $f^*$.

### 3.3 Bandits: Thompson Sampling vs. UCB (Chapter 33)

- **Thompson Sampling (Probability Matching):** Maintain posterior $p(\mathbf{\theta} \mid \mathcal{D}_t)$ over reward parameters. At step $t$, draw **one sample** $\tilde{\mathbf{\theta}}_t \sim p(\mathbf{\theta} \mid \mathcal{D}_t)$ and play $a_t = \arg\max_a \mathbb{E}[r \mid a, \tilde{\mathbf{\theta}}_t]$.
  - *Beta-Bernoulli Bandits:* $\theta_a \sim \text{Beta}(\alpha_a, \beta_a)$, update $(\alpha_{a_t} + r_t, \beta_{a_t} + 1 - r_t)$.
  - *LinUCB / Linear Thompson Sampling (Contextual):* Maintain Bayesian Linear Regression posterior $\mathbf{w} \sim \mathcal{N}(\mathbf{w}_t, V_t)$ ($\mathbf{w}_t \in \mathbb{R}^d, V_t \in \mathbb{R}^{d \times d}$) over context-action features $\mathbf{\phi}(s, a) \in \mathbb{R}^d$.

### 3.4 Control as Probabilistic Inference (Chapter 35 & Levine, 2018)

Why does **Maximum Entropy RL** appear naturally in probabilistic modeling?
Introduce a binary **optimality** random variable $\mathcal{O}_t \in \{0, 1\}$ at every step $t$ with likelihood exponential in reward (for state $\mathbf{s}_t \in \mathbb{R}^{d_s}$, action $\mathbf{a}_t \in \mathbb{R}^{d_a}$, temperature $\alpha > 0$):

$$
p(\mathcal{O}_t = 1 \mid \mathbf{s}_t, \mathbf{a}_t) = \exp\left(\frac{r(\mathbf{s}_t, \mathbf{a}_t)}{\alpha}\right)
$$

(assuming $r \le 0$ or shifted by a constant). Using Variational Inference to approximate the posterior over trajectories $p(\tau \mid \mathcal{O}_{1:T} = 1)$ with a controlled policy distribution $q(\tau) = p(\mathbf{s}_1)\prod_{t=1}^T p(\mathbf{s}_{t+1} \mid \mathbf{s}_t, \mathbf{a}_t)\, \pi(\mathbf{a}_t \mid \mathbf{s}_t)$:

$$
\begin{aligned}
-D_{\text{KL}}\big(q(\tau) \Vert p(\tau \mid \mathcal{O}_{1:T}=1)\big)
&= \mathbb{E}_{\tau \sim q}\left[\sum_{t=1}^T \log p(\mathcal{O}_t=1 \mid \mathbf{s}_t, \mathbf{a}_t) - \log \pi(\mathbf{a}_t \mid \mathbf{s}_t)\right] + \text{const} \\
&= \frac{1}{\alpha} \mathbb{E}_{\tau \sim \pi}\left[\sum_{t=1}^T \Big(r(\mathbf{s}_t, \mathbf{a}_t) + \alpha \mathcal{H}\big(\pi(\cdot \mid \mathbf{s}_t)\big)\Big)\right] + \text{const}
\end{aligned}
$$

(using uniform action prior). **Result:** Maximizing the ELBO over trajectories **identically recovers Maximum Entropy RL (Soft Actor-Critic / Soft Q-Learning)**.

### 3.5 Worked Numericals

**Numerical 1 — Expected Improvement Comparison of Two Candidates:** Current best is $f^+ = 3.0$. Two candidate hyperparameters have GP posteriors:
- Candidate A (near known peak): $\mu_A = 3.5, \sigma_A = 0.5 \implies z_A = \frac{3.5 - 3.0}{0.5} = 1.0$. With $\Phi(1) \approx 0.8413, \phi(1) \approx 0.2420$:

$$
\text{EI}(A) = 0.5(0.8413) + 0.5(0.2420) = 0.4207 + 0.1210 = \mathbf{0.5417}
$$

- Candidate B (unexplored region): $\mu_B = 2.0, \sigma_B = 2.0 \implies z_B = \frac{2.0 - 3.0}{2.0} = -0.5$. With $\Phi(-0.5) \approx 0.3085, \phi(-0.5) \approx 0.3521$:

$$
\text{EI}(B) = (-1.0)(0.3085) + 2.0(0.3521) = -0.3085 + 0.7042 = \mathbf{0.3957}
$$

BayesOpt selects **Candidate A**.

---

## 4. Algorithms, Failure Modes & Edge Cases

### Bayesian Optimization Loop
1. Fit GP surrogate $(K + \sigma_n^2 I_N)^{-1} \mathbf{y}$ on observed dataset $\mathcal{D}_t = \{(\mathbf{x}_i, y_i)\}_{i=1}^t$ ($O(N^3)$ Cholesky).
2. Maximize $\log \text{EI}(\mathbf{x})$ via multi-start `L-BFGS-B` to select $\mathbf{x}_{t+1}$.
3. Evaluate $y_{t+1} = f(\mathbf{x}_{t+1}) + \epsilon$ and append to $\mathcal{D}_{t+1}$.

### Failure Modes & Numerical Caveats
- **Optimizing $\text{EI}(\mathbf{x})$ Is Non-Convex & Underflows:** Even though evaluating the GP takes $O(N^2)$, $\text{EI}(\mathbf{x})$ is multimodal and flat far from data; optimize it using multi-start `L-BFGS-B` on $\log \text{EI}(\mathbf{x})$ (avoiding float underflow when $z_0 \ll -5$).
- **GP Cubic Scaling ($O(N^3)$) & High-$D$ Curse:** Standard GPs become slow for $N > 5{,}000$ or $D > 20$; use sparse inducing points (SVGP) or trust-region BayesOpt (TuRBO) in high dimensions.
- **Reward Scaling in Control as Inference:** Because $p(\mathcal{O}_t = 1 \mid \mathbf{s}_t, \mathbf{a}_t) = \exp(r/\alpha) \le 1$ requires $r \le 0$ (or bounded rewards), uncalibrated temperature $\alpha$ causes either deterministic collapse ($\alpha \to 0$) or uniform random policies ($\alpha \to \infty$).

---

## 5. Lab & Companion Walkthrough

- **PyTorch Lab ([mod06_bayesopt_rl_pytorch.py](mod06_bayesopt_rl_pytorch.py)):**
  - `expected_improvement()` computes $\text{EI}(\mathbf{x})$ using `torch.distributions.Normal` and verifies $\text{EI}(\mu=2, \sigma=1, f^+=1) \approx 1.0833$.
  - `verify_ei_and_thompson()` also simulates a 2-arm Beta-Bernoulli Thompson Sampling bandit ($p = [0.3, 0.8]$) and verifies convergence to the optimal arm.
- **Quiz & Solutions ([02-Quiz-and-Solutions.md](02-Quiz-and-Solutions.md)):** Tests noiseless $\text{EI}(\mathbf{x}_i) = 0$ at evaluated points, Beta-Bernoulli Thompson Sampling updates, Control-as-Inference MaxEnt derivation, and GP-UCB regret bounds.

---

## 6. Summary, Key Takeaways & Navigation

- **Acquisition Functions Balance Explore/Exploit:** $\text{EI}(\mathbf{x}) = (\mu - f^+)\Phi(z_0) + \sigma \phi(z_0)$ combines expected gain above $f^+$ with uncertainty-driven exploration.
- **Posterior Sampling Gives Sublinear Regret:** Thompson Sampling matches the posterior probability of each arm being optimal.
- **RL as Variational Inference:** Minimizing $D_{\text{KL}}(q(\tau) \Vert p(\tau \mid \mathcal{O}_{1:T}=1))$ yields the exact Maximum Entropy RL objective.

← [Previous: Module 05 — State-Space Models & Kalman Filtering](../05-State-Space-Models-and-Kalman-Filtering/01-Chapter-Notes.md) | [Module Index](../README.md) →
