# Week 07: Function Approximation, Linear TD & The Deadly Triad

> **Navigation:** [← Week 06](../Week-06-nStep-TD-Lambda-and-MidSem/01-Lecture-Notes.md) | [Course Home](../README.md) | [Week 07 Quiz & Solutions](./02-Weekly-Quiz-and-Solutions.md) | [PyTorch Lab](./week07_linear_fa_pytorch.py)

---

## 1. Intuition & Motivation: Escaping the Curse of Dimensionality

In Backgammon ($10^{20}$ states), Atari ($256^{84\times 84\times 4}$ states), or continuous robotics, tabular arrays `V[s]` are physically impossible: we can neither store them nor visit every state even once.
**Function Approximation (FA)** parameterizes $\hat{v}(s, \mathbf{w}) \approx V^\pi(s)$ with weights $\mathbf{w} \in \mathbb{R}^d$ ($d \ll |\mathcal{S}|$), allowing **generalization** from visited states to unseen states.

---

## 2. Key Idea: True Gradient vs. Semi-Gradient & The Deadly Triad

- **True Gradient Objective (VE):** $\overline{\text{VE}}(\mathbf{w}) = \sum_{s \in \mathcal{S}} \mu(s) \big[V^\pi(s) - \hat{v}(s, \mathbf{w})\big]^2$, where $\mu(s)$ is the on-policy stationary state distribution.
- **Semi-Gradient TD(0):** Because $V^\pi(s)$ is unknown, we plug in the bootstrapped target $U_t = R_{t+1} + \gamma \hat{v}(S_{t+1}, \mathbf{w}_t)$ and **ignore $\nabla_{\mathbf{w}} \hat{v}(S_{t+1}, \mathbf{w})$** (treating $U_t$ as a fixed constant):

$$
\mathbf{w}_{t+1} = \mathbf{w}_t + \alpha \Big(R_{t+1} + \gamma \hat{v}(S_{t+1}, \mathbf{w}_t) - \hat{v}(S_t, \mathbf{w}_t)\Big) \nabla_{\mathbf{w}} \hat{v}(S_t, \mathbf{w}_t)
$$

> [!WARNING]
> **The Deadly Triad (Sutton & Barto):** Divergence ($\|\mathbf{w}\| \to \infty$) can occur whenever **all three** are present:
> 1. **Function Approximation** (shared weights couple different states)
> 2. **Bootstrapping** (targets depend on current $\mathbf{w}$)
> 3. **Off-Policy Training** (update distribution $b \ne \pi$ breaks positive-definiteness of the Bellman matrix!)

---

## 3. Rigorous Mathematical Formulation & Convergence Proof (IISc Standard)

### 3.1 Linear Value Function Approximation
Let $\hat{v}(s, \mathbf{w}) = \mathbf{w}^T \mathbf{x}(s)$, where $\mathbf{x}(s) \in \mathbb{R}^d$ is the feature vector ($\nabla_{\mathbf{w}} \hat{v} = \mathbf{x}(s)$).
Under **on-policy** sampling with stationary distribution $\mu$ ($\mathbf{D} = \operatorname{diag}(\mu)$), the expected semi-gradient TD(0) update is:

$$
\mathbb{E}_\pi[\Delta \mathbf{w}] = \alpha \big(\mathbf{b} - \mathbf{A}\mathbf{w}\big), \quad \text{where } \mathbf{A} = \mathbf{X}^T \mathbf{D}(\mathbf{I} - \gamma \mathbf{P}^\pi)\mathbf{X}, \quad \mathbf{b} = \mathbf{X}^T \mathbf{D}\mathbf{r}^\pi
$$

- **Why On-Policy Converges (Tsitsiklis & Van Roy, 1997):** Because $\mu^T \mathbf{P}^\pi = \mu^T$, the matrix $\mathbf{D}(\mathbf{I} - \gamma \mathbf{P}^\pi)$ is **positive definite**, so $\mathbf{A}$ is positive definite! Thus $\mathbf{w}_t \to \mathbf{w}_{\text{TD}} = \mathbf{A}^{-1} \mathbf{b}$, minimizing the **Mean Squared Projected Bellman Error (MSPBE)** $\|\hat{\mathbf{v}} - \Pi \mathcal{T}^\pi \hat{\mathbf{v}}\|_\mu^2$, with bound:

$$
\overline{\text{VE}}(\mathbf{w}_{\text{TD}}) \le \frac{1}{1 - \gamma^2} \min_{\mathbf{w}} \overline{\text{VE}}(\mathbf{w})
$$

- **Why Off-Policy Diverges (Baird's Counterexample):** Under $b \ne \pi$, $\mathbf{D}_b(\mathbf{I} - \gamma \mathbf{P}^\pi)$ can have **negative eigenvalues**, causing $\mathbf{w}_t$ to blow up exponentially even when $V^* = 0$ everywhere!

---

## 4. Research Context
- **Gradient TD (Sutton et al., 2009 — GTD2 / TDC):** Fixes off-policy divergence by performing true SGD on the MSPBE using a two-timescale secondary weight vector.
- **Emphatic TD (Sutton, Mahmood & White, 2016):** Reweights updates by follow-on interest to restore positive-definiteness off-policy.

---

## 5. Worked Numerical: Linear Semi-Gradient TD(0) Step
Features: $\mathbf{x}(s_1) = [1, 2]^T$, $\mathbf{x}(s_2) = [2, 1]^T$. Current weights $\mathbf{w} = [1.0, 0.5]^T$.
Transition: $s_1 \xrightarrow{r = 3.0} s_2$, $\gamma = 0.5, \alpha = 0.1$.
1. $\hat{v}(s_1, \mathbf{w}) = 1(1.0) + 2(0.5) = \mathbf{2.0}$; $\hat{v}(s_2, \mathbf{w}) = 2(1.0) + 1(0.5) = \mathbf{2.5}$.
2. TD error $\delta = 3.0 + 0.5(2.5) - 2.0 = \mathbf{2.25}$.
3. Update: $\mathbf{w}_{\text{new}} = [1.0, 0.5]^T + 0.1(2.25)[1, 2]^T = \mathbf{[1.225, 0.95]^T}$.

### Numerical 2: Semi-Gradient Monte Carlo Update

Using linear approximator $\hat{v}(s, \mathbf{w}) = \mathbf{w}^T \mathbf{x}(s)$ with $\mathbf{w}_0 = [1.0, -0.5]^T$, feature $\mathbf{x}(s) = [2.0, 1.0]^T$, step size $\alpha = 0.1$, and observed Monte Carlo return $G = 4.5$, compute $\mathbf{w}_1$.

**Solution:**
1. Current prediction: $\hat{v}(s, \mathbf{w}_0) = 1.0(2.0) + (-0.5)(1.0) = 1.5$.
2. Error: $G - \hat{v}(s, \mathbf{w}_0) = 4.5 - 1.5 = 3.0$.
3. Update:

$$
\mathbf{w}_1 = \mathbf{w}_0 + \alpha \big(G - \hat{v}(s, \mathbf{w}_0)\big)\mathbf{x}(s) = \begin{bmatrix} 1.0 \\ -0.5 \end{bmatrix} + 0.1(3.0)\begin{bmatrix} 2.0 \\ 1.0 \end{bmatrix} = \begin{bmatrix} 1.6 \\ -0.2 \end{bmatrix}
$$

### Numerical 3: Baird's Counterexample Divergence Check (Deadly Triad)

Suppose $\gamma = 0.9$, a single weight $w$ updates via off-policy semi-gradient TD(0) on a transition from state $s$ ($x(s) = 1$) to $s'$ ($x(s') = 2$) with reward $r = 0$, so $\delta = 0 + 0.9(2w) - w = 0.8 w$. With $\alpha = 0.5$, trace $w_t$ for $t=1, 2$ starting from $w_0 = 1$.

**Solution:**
Update rule: $w_{t+1} = w_t + 0.5(0.8 w_t)(1) = 1.4 w_t$.
- $w_1 = 1.4(1) = \mathbf{1.4}$, $w_2 = 1.4(1.4) = \mathbf{1.96} \to +\infty$! (Off-policy + bootstrapping + function approx divergence!)
