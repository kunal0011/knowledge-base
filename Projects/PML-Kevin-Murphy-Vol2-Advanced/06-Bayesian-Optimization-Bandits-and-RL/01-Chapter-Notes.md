# Module 06: Bayesian Optimization, Bandits (Thompson Sampling & UCB), and Reinforcement Learning

> **Book:** Kevin P. Murphy, *PML: Advanced Topics* (Vol. 2), Part V (Decision Making)  
> **Companion Lab:** [mod06_bayesopt_rl_pytorch.py](mod06_bayesopt_rl_pytorch.py)

---

## 1. Key Intuition (Active Information Gathering)

In Parts I–IV, data $\mathcal{D}$ was passively handed to us. In **Part V (Decision Making)**, the agent **chooses** which actions/queries $\mathbf{x}_t$ to run next, balancing **exploration** (reducing uncertainty) and **exploitation** (maximizing reward):
1. **Bayesian Optimization (BayesOpt):** Optimize an expensive black-box function $f(\mathbf{x})$ (like hyperparameter tuning or drug design) by fitting a **Gaussian Process** surrogate and maximizing an **Acquisition Function** (Expected Improvement, GP-UCB).
2. **Bandits & Thompson Sampling:** Sample a model $\theta_t \sim p(\theta \mid \mathcal{D}_t)$ from the posterior and act greedily w.r.t. $\theta_t$!
3. **Reinforcement Learning as Probabilistic Inference:** Frame trajectory control as **Control as Inference**, where Maximum Entropy RL (SAC) emerges directly from Variational Inference!

---

## 2. Rigorous Mathematical Formulations & Derivations

### 2.1 Expected Improvement (EI) Acquisition Function
Given a GP posterior $f(\mathbf{x}) \sim \mathcal{N}(\mu(\mathbf{x}), \sigma^2(\mathbf{x}))$ and best observed value $f^+ = \max_{i \le t} f(\mathbf{x}_i)$, define improvement $I(\mathbf{x}) = \max\big(0,\; f(\mathbf{x}) - f^+\big)$.
Integrating over $f(\mathbf{x}) = \mu(\mathbf{x}) + \sigma(\mathbf{x}) Z$ ($Z \sim \mathcal{N}(0, 1)$) with $z_0 = \frac{\mu(\mathbf{x}) - f^+}{\sigma(\mathbf{x})}$:
$$\text{EI}(\mathbf{x}) = \mathbb{E}[I(\mathbf{x})] = \big(\mu(\mathbf{x}) - f^+\big)\Phi(z_0) + \sigma(\mathbf{x})\phi(z_0)$$
where $\Phi$ and $\phi$ are the standard normal CDF and PDF!
- First term rewards **high predicted mean** (exploitation).
- Second term rewards **high uncertainty $\sigma(\mathbf{x})$** (exploration).

### 2.2 GP-UCB & Thompson Sampling
- **GP-UCB:** $\alpha_{\text{UCB}}(\mathbf{x}) = \mu(\mathbf{x}) + \sqrt{\beta_t}\,\sigma(\mathbf{x})$ (Srinivas et al., 2010 proved sublinear regret bounds!).
- **Thompson Sampling (Probability Matching):** Select arm $a_t = \arg\max_a \mathbb{E}[r \mid a, \theta_t]$ where $\theta_t \sim p(\theta \mid \mathcal{D}_t)$ (e.g., $\theta_a \sim \text{Beta}(\alpha_a, \beta_a)$ for Bernoulli bandits).

### 2.3 Control as Inference (Levine, 2018 / Murphy Vol. 2)
Introduce binary "optimality" variables $\mathcal{O}_t \in \{0, 1\}$ with $p(\mathcal{O}_t = 1 \mid s_t, a_t) = \exp\big(r(s_t, a_t)/\alpha\big)$. Computing the posterior over trajectories $\tau$ given $\mathcal{O}_{1:T} = 1$ via Variational Inference minimizes $D_{\text{KL}}(q(\tau) \| p(\tau \mid \mathcal{O}_{1:T}=1))$, yielding the exact **Maximum Entropy RL** objective:
$$\max_\pi \; \mathbb{E}_\pi\left[\sum_t r(s_t, a_t) + \alpha \mathcal{H}\big(\pi(\cdot \mid s_t)\big)\right]$$

---

## 3. Worked Numericals

### Numerical 1: Expected Improvement (EI) at an Untried Point
Suppose $f^+ = 2.0$, and at candidate $\mathbf{x}$ the GP predicts $\mu(\mathbf{x}) = 2.0$ and $\sigma(\mathbf{x}) = 1.5$. Compute $\text{EI}(\mathbf{x})$.

**Solution:**
1. $z_0 = \frac{\mu(\mathbf{x}) - f^+}{\sigma(\mathbf{x})} = \frac{2.0 - 2.0}{1.5} = 0$.
2. At $z_0 = 0$: $\Phi(0) = 0.5$ and $\phi(0) = \frac{1}{\sqrt{2\pi}} \approx 0.3989$.
3. $\text{EI}(\mathbf{x}) = (0)(0.5) + 1.5(0.3989) \approx \mathbf{0.5984}$.
Even though $\mu(\mathbf{x}) = f^+$ offers zero mean gain, high uncertainty $\sigma = 1.5$ makes $\text{EI} > 0$!

---

## 4. Checklist
- [ ] Derive $\text{EI}(\mathbf{x}) = (\mu - f^+)\Phi(z_0) + \sigma \phi(z_0)$ and explain its two terms.
- [ ] Connect Control-as-Inference to Maximum Entropy RL (SAC).
- [ ] Run [mod06_bayesopt_rl_pytorch.py](mod06_bayesopt_rl_pytorch.py) to verify EI and Beta-Bernoulli Thompson Sampling.
