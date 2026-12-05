# Module 05: State-Space Models — HMMs (Forward-Backward / Viterbi), Kalman Filters, and Particle Filters

| Attribute | Details |
| :--- | :--- |
| **Module** | [Vol. 2 Index](../README.md) |
| **Book Chapters** | Kevin P. Murphy, *Probabilistic Machine Learning: Advanced Topics* (Vol. 2, MIT Press, 2023), Part IV (Ch. 29–30) |
| **Prerequisites** | [Module 01: VI & Laplace](../01-Variational-Inference-and-CAVI/01-Chapter-Notes.md), [Module 02: MCMC & HMC](../02-MCMC-Metropolis-HMC-and-NUTS/01-Chapter-Notes.md) |
| **Companion Lab** | [mod05_kalman_hmm_pytorch.py](mod05_kalman_hmm_pytorch.py) |
| **Quiz & Solutions** | [02-Quiz-and-Solutions.md](02-Quiz-and-Solutions.md) |
| **Key Concepts** | Hidden Markov Models (HMM), Forward-Backward, Viterbi, Kalman Filter & Gain, Joseph Stabilized Form, EKF, UKF, Particle Filters |

---

## 1. Chapter Overview & Visual Architecture

Sequential data in robotics, finance, speech, and control is rarely a fully observed MDP—the true state $\mathbf{z}_t$ (e.g., a robot's exact position/velocity, or a hidden phoneme) is **latent**, and we only observe noisy measurements $\mathbf{y}_t$. State-Space Models (SSMs) infer the posterior over latent states $\mathbf{z}_t$ given observations $\mathbf{y}_{1:t}$ (filtering) or $\mathbf{y}_{1:T}$ (smoothing), using exact dynamic programming for discrete HMMs, exact Gaussian conditioning for Linear-Gaussian SSMs, and linearization or Sequential Monte Carlo for nonlinear systems.

```mermaid
flowchart LR
    Z1["z_1 (Latent State)"] -->|"Transition p(z_2 given z_1)"| Z2["z_2 (Latent State)"]
    Z2 -->|"Transition p(z_3 given z_2)"| Z3["z_3 (Latent State)"]
    Z1 -->|"Emission p(y_1 given z_1)"| Y1["y_1 (Observation)"]
    Z2 -->|"Emission p(y_2 given z_2)"| Y2["y_2 (Observation)"]
    Z3 -->|"Emission p(y_3 given z_3)"| Y3["y_3 (Observation)"]
```

---

## 2. Beginner Intuition ("Why This Exists")

If observations $\mathbf{y}_t$ are noisy, trusting a single raw sensor reading $\mathbf{y}_t$ amplifies sensor noise, whereas ignoring $\mathbf{y}_t$ and relying only on dead-reckoning dynamics $\mathbf{z}_t = A\mathbf{z}_{t-1}$ causes unbounded drift. Optimal filtering maintains a **belief state** $p(\mathbf{z}_t \mid \mathbf{y}_{1:t})$ that weighs dynamics uncertainty ($Q$) against sensor uncertainty ($R$) at every step.

Murphy classifies **State-Space Models (SSMs)** into three core inference regimes:
1. **Discrete Latent State ($z_t \in \{1, \dots, K\}$) $\to$ HMM:** Solved **exactly** in $O(T K^2)$ by Forward-Backward & Viterbi.
2. **Continuous Linear-Gaussian ($\mathbf{z}_t \in \mathbb{R}^D$) $\to$ Kalman Filter & RTS Smoother:** Solved **exactly** in $O(T D^3)$ via Gaussian prediction & conditioning.
3. **Nonlinear / Non-Gaussian $\to$ EKF / UKF / Particle Filters (Sequential Monte Carlo):** Approximate filtering via linearization, unscented sigma points, or weighted particles.

---

## 3. Core Mathematics & Derivations

### 3.1 Hidden Markov Models (HMMs): Exact Inference in $O(T K^2)$

An HMM is specified by initial distribution $\mathbf{\pi} \in \mathbb{R}^K$, transition matrix $A \in \mathbb{R}^{K \times K}$ with $A_{ij} = P(z_t = j \mid z_{t-1} = i)$, and emission model $B_j(\mathbf{y}_t) = p(\mathbf{y}_t \mid z_t = j)$.

1. **Filtering $p(z_t \mid \mathbf{y}_{1:t})$ (Forward Algorithm):**

$$
\alpha_t(j) \triangleq p(z_t = j, \mathbf{y}_{1:t}) = B_j(\mathbf{y}_t) \sum_{i=1}^K \alpha_{t-1}(i) A_{ij}
$$

   *(Always normalize $\tilde{\alpha}_t$ at every step in code to prevent floating-point underflow as $T$ grows.)*
2. **Smoothing $p(z_t \mid \mathbf{y}_{1:T})$ (Forward-Backward Algorithm):** Combines forward belief $\alpha_t(j)$ with future likelihood $\beta_t(j) = p(\mathbf{y}_{t+1:T} \mid z_t = j)$:

$$
\beta_t(i) = \sum_{j=1}^K A_{ij} B_j(\mathbf{y}_{t+1}) \beta_{t+1}(j), \qquad p(z_t = j \mid \mathbf{y}_{1:T}) \propto \alpha_t(j)\beta_t(j)
$$

3. **MAP Sequence $\arg\max_{z_{1:T}} p(z_{1:T} \mid \mathbf{y}_{1:T})$ (Viterbi Algorithm):** Replaces $\sum_i$ in the Forward recursion with $\max_i$ in log-space and keeps backpointers. *(Crucial distinction: Smoothing maximizes **marginal** accuracy per step, which can jump across impossible transitions; Viterbi finds the globally most probable **joint path**.)*

### 3.2 Linear-Gaussian State-Space Models: Exact Kalman Filter Derivation

System dynamics and measurement equations with state $\mathbf{z}_t \in \mathbb{R}^D$, observation $\mathbf{y}_t \in \mathbb{R}^O$, $A \in \mathbb{R}^{D \times D}$, $Q \in \mathbb{R}^{D \times D}$, $C \in \mathbb{R}^{O \times D}$, and $R \in \mathbb{R}^{O \times O}$:

$$
\mathbf{z}_t = A \mathbf{z}_{t-1} + \mathbf{\epsilon}_t \quad (\mathbf{\epsilon}_t \sim \mathcal{N}(\mathbf{0}, Q)), \qquad \mathbf{y}_t = C \mathbf{z}_t + \mathbf{\delta}_t \quad (\mathbf{\delta}_t \sim \mathcal{N}(\mathbf{0}, R))
$$

Assume filtered posterior at $t-1$ is $\mathbf{z}_{t-1} \mid \mathbf{y}_{1:t-1} \sim \mathcal{N}(\mathbf{\mu}_{t-1}, \Sigma_{t-1})$.

**Step 1 — Predict Step (Chapman-Kolmogorov / Affine Gaussian):**
Propagate $\mathbf{z}_{t-1}$ through linear dynamics $A$ and add independent process noise $Q$:

$$
\mathbf{\mu}_{t\mid t-1} = A \mathbf{\mu}_{t-1}, \qquad \Sigma_{t\mid t-1} = A \Sigma_{t-1} A^T + Q
$$

**Step 2 — Measurement Update Step (Exact Linear-Gaussian Conditioning):**
Write the joint distribution of $(\mathbf{z}_t, \mathbf{y}_t)$ given $\mathbf{y}_{1:t-1}$:

$$
\begin{bmatrix} \mathbf{z}_t \\ \mathbf{y}_t \end{bmatrix} \Bigg| \mathbf{y}_{1:t-1} \sim \mathcal{N}\left(\begin{bmatrix} \mathbf{\mu}_{t\mid t-1} \\ C \mathbf{\mu}_{t\mid t-1} \end{bmatrix},\;\; \begin{bmatrix} \Sigma_{t\mid t-1} & \Sigma_{t\mid t-1} C^T \\ C \Sigma_{t\mid t-1} & S_t \end{bmatrix}\right), \qquad S_t = C \Sigma_{t\mid t-1} C^T + R \in \mathbb{R}^{O \times O}
$$

Conditioning $\mathbf{z}_t$ on $\mathbf{y}_t$ via Vol. 1 Ch. 3 gives the **Kalman Gain** $K_t = \Sigma_{t\mid t-1} C^T S_t^{-1} \in \mathbb{R}^{D \times O}$:

$$
\mathbf{\mu}_t = \mathbf{\mu}_{t\mid t-1} + K_t\big(\mathbf{y}_t - C\mathbf{\mu}_{t\mid t-1}\big), \qquad \Sigma_t = (I_D - K_t C)\Sigma_{t\mid t-1}
$$

- **Innovation (Residual):** $\mathbf{e}_t = \mathbf{y}_t - C\mathbf{\mu}_{t\mid t-1} \in \mathbb{R}^O$ is the "surprise" in the new sensor reading.
- **Joseph Stabilized Covariance Form:** In finite precision, $(I_D - K_t C)\Sigma_{t\mid t-1}$ can lose symmetry; production filters use:

$$
\Sigma_t = (I_D - K_t C)\Sigma_{t\mid t-1}(I_D - K_t C)^T + K_t R K_t^T
$$

  which is **guaranteed symmetric PSD**.

### 3.3 Nonlinear Filtering: EKF, UKF & Particle Filters (Ch. 30)

- **Extended Kalman Filter (EKF):** Linearizes nonlinear $f(\mathbf{z})$ and $h(\mathbf{z})$ via first-order Taylor Jacobians $F_t = J_f(\mathbf{\mu}_{t-1}), H_t = J_h(\mathbf{\mu}_{t\mid t-1})$. Fails if $f$ is strongly curved.
- **Unscented Kalman Filter (UKF):** Propagates $2D + 1$ deterministic **sigma points** directly through $f$ and $h$ without Jacobians, capturing mean and covariance accurately to **2nd/3rd order**.
- **Particle Filters (Sequential Monte Carlo):** Approximates arbitrary multimodal/non-Gaussian posteriors with $P$ weighted particles $\{(\mathbf{z}_t^{(p)}, w_t^{(p)})\}_{p=1}^P$, resampling whenever Effective Sample Size $N_{\text{eff}} = 1 / \sum_p (w_t^{(p)})^2$ drops below $P / 2$.

### 3.4 Worked Numericals

**Numerical 1 — 1D Kalman Filter Over 2 Steps (Steady-State Intuition):** Let $A = 1, Q = 1, C = 1, R = 3$, starting from $\mu_0 = 0, \sigma_0^2 = 3$. Observe $y_1 = 8$.
1. **Predict:** $\mu_{1\mid 0} = 0$, $\sigma_{1\mid 0}^2 = 3 + 1 = 4$.
2. **Gain:** $K_1 = \frac{4}{4 + 3} = \frac{4}{7} \approx 0.5714$.
3. **Update:** $\mu_1 = 0 + \frac{4}{7}(8 - 0) = \frac{32}{7} \approx \mathbf{4.5714}$, $\sigma_1^2 = (1 - \frac{4}{7})(4) = \frac{12}{7} \approx \mathbf{1.7143}$.

**Numerical 2 — HMM Forward Step:** A 2-state HMM has $A = \begin{bmatrix} 0.7 & 0.3 \\ 0.4 & 0.6 \end{bmatrix}$, current filtered belief $\tilde{\alpha}_1 = [0.5, 0.5]$, and emission likelihoods at $t=2$ equal to $B(\mathbf{y}_2) = [0.2, 0.8]$. Compute the normalized filtered belief $\tilde{\alpha}_2$.
1. Predictive belief: $p(z_2 \mid y_1) = \tilde{\alpha}_1 A = [0.5(0.7)+0.5(0.4),\; 0.5(0.3)+0.5(0.6)] = [0.55, 0.45]$.
2. Multiply by emission $B(\mathbf{y}_2)$: $[0.55 \times 0.2,\; 0.45 \times 0.8] = [0.11, 0.36]$.
3. Normalize (sum $= 0.47$): $\tilde{\alpha}_2 = [\frac{0.11}{0.47},\; \frac{0.36}{0.47}] \approx [\mathbf{0.2340},\; \mathbf{0.7660}]$.

---

## 4. Algorithms, Failure Modes & Edge Cases

### Particle Filter (Sequential Importance Resampling)
1. **Propagate:** Sample $\mathbf{z}_t^{(p)} \sim p(\mathbf{z}_t \mid \mathbf{z}_{t-1}^{(p)})$ for $p = 1, \dots, P$.
2. **Weight:** Set $\tilde{w}_t^{(p)} = w_{t-1}^{(p)} \, p(\mathbf{y}_t \mid \mathbf{z}_t^{(p)})$ and normalize $w_t^{(p)} = \tilde{w}_t^{(p)} / \sum_j \tilde{w}_t^{(j)}$.
3. **Resample:** If $N_{\text{eff}} = 1 / \sum_p (w_t^{(p)})^2 < P/2$, perform systematic resampling and reset $w_t^{(p)} = 1/P$.

### Failure Modes & Numerical Caveats
- **Numerical Underflow in HMMs:** Multiplying $T = 1000$ probabilities $< 1$ hits $0.0$ in float64; always normalize $\tilde{\alpha}_t$ at each step (Forward-Backward) or work in log-space (Viterbi).
- **Covariance Asymmetry / Negative Eigenvalues in Kalman Filters:** Naive $\Sigma_t = (I - K_t C)\Sigma_{t\mid t-1}$ loses symmetry due to floating-point subtraction; always use the **Joseph stabilized form** or square-root Cholesky filtering.
- **Particle Degeneracy & Sample Impoverishment:** Without resampling, one particle's weight approaches $1$; with too-frequent resampling in low process noise $Q \approx 0$, all particles collapse onto a single ancestor.

---

## 5. Lab & Companion Walkthrough

- **PyTorch Lab ([mod05_kalman_hmm_pytorch.py](mod05_kalman_hmm_pytorch.py)):**
  - `verify_kalman_1d()` executes one Predict + Update cycle ($A=1, Q=2, C=1, R=6, y=12$) and asserts exact agreement with $K = 1/3$, $\mu_1 = 20/3$, and $\sigma_1^2 = 2.0$.
- **Quiz & Solutions ([02-Quiz-and-Solutions.md](02-Quiz-and-Solutions.md)):** Tests Kalman Gain limits ($R \to 0$ vs. $R \to \infty$), Forward-Backward vs. Viterbi, Joseph form stability, and Particle Filter resampling.

---

## 6. Summary, Key Takeaways & Navigation

- **Discrete vs. Continuous Exactness:** HMMs solve discrete sequential inference in $O(T K^2)$; Kalman Filters solve Linear-Gaussian inference in $O(T D^3)$.
- **Kalman Gain Balances Trust:** $K_t = \Sigma_{t\mid t-1} C^T (C \Sigma_{t\mid t-1} C^T + R)^{-1}$ interpolates between trusting dynamics ($R \to \infty \implies K_t \to 0$) and trusting sensors ($R \to 0 \implies K_t C \to I$).
- **Nonlinear Regimes:** EKF uses first-order Jacobians, UKF uses $2D+1$ sigma points, and Particle Filters handle arbitrary multimodal non-Gaussian posteriors.

← [Previous: Module 04 — EBMs, Score Matching & Diffusion](../04-EBMs-Score-Matching-and-Diffusion/01-Chapter-Notes.md) | [Module Index](../README.md) | [Next: Module 06 — BayesOpt, Bandits & RL](../06-Bayesian-Optimization-Bandits-and-RL/01-Chapter-Notes.md) →
