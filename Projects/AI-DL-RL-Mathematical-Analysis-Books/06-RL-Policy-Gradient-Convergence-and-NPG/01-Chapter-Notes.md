# Chapter 06 (RL Math Analysis): Global Convergence of Policy Gradients and Natural PG / Mirror Descent

> **Books & References:**
> - Agarwal, Jiang, Kakade & Sun (AJKS), *Reinforcement Learning: Theory and Algorithms* (2022), Ch. 11–12 (Policy Gradient Methods)
> - Agarwal, Kakade, Lee & Mahajan (2021), *On the Theory of Policy Gradient Methods: Optimality, Approximation, and Distribution Shift*
> - Sutton & Barto (2018), Ch. 13 (Policy Gradient Methods)
> **Companion Lab:** [ch06_pg_convergence_pytorch.py](ch06_pg_convergence_pytorch.py)

---

## 1. Intuition & Motivation (Global Optimality Despite Non-Convexity)

In Week 09–10 of RL, we saw that the expected return $J(\theta) = V^{\pi_\theta}(\mu)$ is **non-convex** in the policy parameters $\theta$ (even in the simplest 1-state tabular Softmax case!).
In general non-convex optimization, Gradient Ascent can get trapped in poor local maxima or saddle points. Yet **REINFORCE**, **NPG**, **TRPO**, and **PPO** reliably find optimal policies!

**Agarwal, Kakade, Lee & Mahajan (2021)** proved *why*:
1. **Gradient Domination (Non-Convex $\to$ Global Optimality):** Under Softmax parameterization and full state coverage, **every stationary point ($\nabla_\theta V^{\pi_\theta} = \mathbf{0}$) is globally optimal**!
2. **Why Vanilla Softmax PG Can Still Crawl:** Because $\frac{\partial V^{\pi_\theta}(\rho)}{\partial \theta_{s,a}} \propto d_\rho^{\pi_\theta}(s)\, \pi_\theta(a \mid s)\, A^{\pi_\theta}(s, a)$, if $\pi_\theta(a^* \mid s)$ starts small, the gradient vanishes proportionally to $\pi_\theta(a^* \mid s)$, causing exponentially slow plateaus!
3. **Natural Policy Gradient (NPG) = Exponentiated Mirror Descent:** Preconditioning by the Fisher Information Matrix $F(\theta)^\dagger$ **cancels** $d_\rho^{\pi_\theta}(s)$ and $\pi_\theta(a \mid s)$, yielding a **dimension-free $O(1/T)$** global convergence rate!

---

## 2. Rigorous Mathematical Formulations & Complete Proofs

### 2.1 Exact Softmax Policy Gradient & Gradient Domination
For tabular Softmax policy $\pi_\theta(a \mid s) = \frac{e^{\theta_{s, a}}}{\sum_{a'} e^{\theta_{s, a'}}}$:
$$\nabla_{\theta_{s, \cdot}} \log \pi_\theta(a \mid s) = \mathbf{e}_a - \pi_\theta(\cdot \mid s)$$
Plugging this into the Policy Gradient Theorem $\nabla_\theta V^{\pi_\theta}(\rho) = \frac{1}{1-\gamma}\mathbb{E}_{s \sim d_\rho^{\pi_\theta}, a \sim \pi_\theta}[\nabla_\theta \log \pi_\theta(a \mid s) Q^{\pi_\theta}(s, a)]$ gives the **exact coordinate derivative**:
$$\frac{\partial V^{\pi_\theta}(\rho)}{\partial \theta_{s, a}} = \frac{1}{1 - \gamma} d_\rho^{\pi_\theta}(s) \, \pi_\theta(a \mid s) \, A^{\pi_\theta}(s, a)$$

**Gradient Domination Lemma (AJKS Lemma 11.4):**
Assume the restart/exploration distribution $\rho(s) > 0\;\forall s$, so $d_\rho^{\pi_\theta}(s) \ge (1 - \gamma)\rho(s) > 0$. By the Performance Difference Lemma:
$$V^*(\mu) - V^{\pi_\theta}(\mu) = \frac{1}{1 - \gamma}\sum_{s} d_\mu^{\pi^*}(s) \sum_a \pi^*(a \mid s) A^{\pi_\theta}(s, a) \le \frac{1}{1 - \gamma} \left\|\frac{d_\mu^{\pi^*}}{d_\rho^{\pi_\theta}}\right\|_\infty \sum_s d_\rho^{\pi_\theta}(s) \max_a A^{\pi_\theta}(s, a)$$
Thus, if $\nabla_\theta V^{\pi_\theta}(\rho) = \mathbf{0}$ and $\pi_\theta(a \mid s) > 0$ everywhere, then $A^{\pi_\theta}(s, a) = 0$ everywhere, forcing **$V^*(\mu) - V^{\pi_\theta}(\mu) = 0$**!

### 2.2 Equivalence of Tabular NPG and Mirror Descent (Exact Proof)
The Fisher Information Matrix for policy $\pi_\theta$ under state distribution $d_\rho^{\pi_\theta}$ is:
$$F_\rho(\theta) = \mathbb{E}_{s \sim d_\rho^{\pi_\theta},\, a \sim \pi_\theta(\cdot \mid s)}\big[\nabla_\theta \log \pi_\theta(a \mid s)\, \nabla_\theta \log \pi_\theta(a \mid s)^T\big]$$
By definition of Natural Policy Gradient, $\mathbf{w}_t = F_\rho(\theta_t)^\dagger \nabla_\theta V^{\pi_{\theta_t}}(\rho)$ is the minimum-norm solution to the Compatible Function Approximation problem:
$$\mathbf{w}_t = \arg\min_{\mathbf{w}} \; \mathbb{E}_{s \sim d_\rho^{\pi_t},\, a \sim \pi_t}\Big[\big(\mathbf{w}^T \nabla_\theta \log \pi_t(a \mid s) - A^{\pi_t}(s, a)\big)^2\Big]$$
For tabular Softmax, $\mathbf{w}^T \nabla_\theta \log \pi_t(a \mid s) = w_{s, a} - \sum_{a'} \pi_t(a' \mid s) w_{s, a'}$. Setting $w_{s, a} = \frac{1}{1-\gamma} Q^{\pi_t}(s, a)$ gives:
$$w_{s, a} - \mathbb{E}_{a' \sim \pi_t}[w_{s, a'}] = \frac{1}{1-\gamma}\big(Q^{\pi_t}(s, a) - V^{\pi_t}(s)\big) = \frac{1}{1-\gamma} A^{\pi_t}(s, a)$$
achieving **exact zero regression error**! Therefore, $\theta_{t+1} = \theta_t + \eta (1-\gamma) \mathbf{w}_t$ updates $\theta_{s,a}^{(t+1)} = \theta_{s,a}^{(t)} + \eta Q^{\pi_t}(s, a)$, which exponentiates to **Multiplicative Weights / Mirror Descent**:
$$\pi_{t+1}(a \mid s) = \frac{\pi_t(a \mid s) \exp\big(\eta \, Q^{\pi_t}(s, a)\big)}{Z_t(s)}$$

### 2.3 Dimension-Free $O(1/T)$ Convergence Proof Sketch (KL Potential)
Track the KL divergence from optimal $\pi^*$ to $\pi_t$ at each state: $\Phi_t(s) = D_{\text{KL}}\big(\pi^*(\cdot \mid s) \,\|\, \pi_t(\cdot \mid s)\big)$.
From $\pi_{t+1}(a \mid s) = \pi_t(a \mid s) e^{\eta Q^{\pi_t}(s, a)} / Z_t(s)$:
$$\Phi_t(s) - \Phi_{t+1}(s) = \sum_a \pi^*(a \mid s) \log \frac{\pi_{t+1}(a \mid s)}{\pi_t(a \mid s)} = \eta \sum_a \pi^*(a \mid s) Q^{\pi_t}(s, a) - \log Z_t(s)$$
Using Hoeffding / quadratic bound on $\log Z_t(s) = \log \mathbb{E}_{a \sim \pi_t}[e^{\eta Q^{\pi_t}(s, a)}] \le \eta V^{\pi_t}(s) + \frac{\eta^2}{2(1-\gamma)^2}$:
$$\eta \mathbb{E}_{a \sim \pi^*}[A^{\pi_t}(s, a)] \le \Phi_t(s) - \Phi_{t+1}(s) + \frac{\eta^2}{2(1-\gamma)^2}$$
Taking expectation over $s \sim d_\mu^{\pi^*}$, using the Performance Difference Lemma on the LHS, telescoping over $t = 0, \dots, T-1$ (with $\Phi_0(s) \le \log |\mathcal{A}|$ for uniform $\pi_0$), and choosing $\eta = \frac{1-\gamma}{\sqrt{T}}$ (or exact step analysis with $\log Z_t$):
$$V^*(\rho) - V^{\pi_T}(\rho) \le \frac{\log |\mathcal{A}|}{(1 - \gamma)^2 T} \qquad \Big(\text{and geometric } O(e^{-cT}) \text{ with entropy regularization!}\Big)$$

---

## 3. Worked Numericals

### Numerical 1: Two Steps of Tabular NPG vs. Optimal Policy
Let $S = 1$ (bandit/1-state MDP), $A = 2$, $r = [1.0, 0.0]$, $\gamma = 0.5$, so $Q^* = [2.0, 1.0]$? Wait: for a 1-state MDP with $r = [1.0, 0.0]$ and deterministic self-loop $s' = s$, under uniform $\pi_0 = [0.5, 0.5]$, $V^{\pi_0} = \frac{0.5}{1 - 0.5} = 1.0$, so $Q^{\pi_0} = r + 0.5(1.0) = [1.5, 0.5]$.
Apply 1 step of NPG with $\eta = 1.0$:
$$\pi_1(a_1) = \frac{0.5 e^{1.5}}{0.5 e^{1.5} + 0.5 e^{0.5}} = \frac{e^1}{e^1 + 1} \approx \mathbf{0.7311}, \qquad \pi_1(a_2) \approx \mathbf{0.2689}$$

### Numerical 2: NPG Iteration Budget
Using $V^* - V^{\pi_T} \le \frac{\ln |\mathcal{A}|}{(1-\gamma)^2 T}$ with $|\mathcal{A}| = 10$ ($\ln 10 \approx 2.3026$), $\gamma = 0.9$, and target error $\epsilon = 0.05$:
$$T \ge \frac{2.3026}{(0.1)^2 \times 0.05} = \frac{2.3026}{0.0005} \approx \mathbf{4{,}606\text{ iterations}}$$
Notice this bound has **zero dependence on $|\mathcal{S}|$**!

---

## 4. Common Pitfalls & Summary Checklist

- **Pitfall 1 — Concentrability Coefficient $\left\|\frac{d_\mu^{\pi^*}}{d_\rho^{\pi_\theta}}\right\|_\infty$:** Global convergence still requires the exploration distribution $\rho$ to cover states visited by $\pi^*$; without coverage, PG can fail to discover unvisited rewarding states!
- **Checklist:** [ ] Prove Softmax PG stationary points are globally optimal under coverage; [ ] Derive NPG $\equiv$ Mirror Descent; [ ] Run [ch06_pg_convergence_pytorch.py](ch06_pg_convergence_pytorch.py).
