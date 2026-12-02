# Module 05: State-Space Models — HMMs, Forward-Backward, and the Kalman Filter

> **Book:** Kevin P. Murphy, *PML: Advanced Topics* (Vol. 2), Part IV (State-Space Models)  
> **Companion Lab:** [mod05_kalman_hmm_pytorch.py](mod05_kalman_hmm_pytorch.py)

---

## 1. Key Intuition (Latent Markov Chains Over Time)

In a **State-Space Model (SSM)**, a hidden state $\mathbf{z}_t$ evolves over time according to a Markov chain $p(\mathbf{z}_t \mid \mathbf{z}_{t-1})$, and at each step we observe a noisy measurement $\mathbf{y}_t \sim p(\mathbf{y}_t \mid \mathbf{z}_t)$:
- **Discrete latent state $z_t \in \{1, \dots, K\}$:** **Hidden Markov Model (HMM)** $\to$ solved in $O(T K^2)$ by **Forward-Backward** (marginals) and **Viterbi** (MAP sequence).
- **Continuous linear-Gaussian latent state $\mathbf{z}_t \in \mathbb{R}^d$:** **Kalman Filter** $\to$ exact closed-form Bayesian filtering!

---

## 2. Rigorous Mathematical Formulations & Derivations

### 2.1 Linear-Gaussian State-Space Model & Kalman Filter Equations
System dynamics and observation model:
$$\mathbf{z}_t = A \mathbf{z}_{t-1} + \boldsymbol{\epsilon}_t \quad (\boldsymbol{\epsilon}_t \sim \mathcal{N}(\mathbf{0}, Q)), \qquad \mathbf{y}_t = C \mathbf{z}_t + \boldsymbol{\delta}_t \quad (\boldsymbol{\delta}_t \sim \mathcal{N}(\mathbf{0}, R))$$
Suppose at $t-1$ the filtered belief is $\mathbf{z}_{t-1} \mid \mathbf{y}_{1:t-1} \sim \mathcal{N}(\boldsymbol{\mu}_{t-1}, \Sigma_{t-1})$. Every Kalman step has two stages:
1. **Predict Step (Time Update — propagates uncertainty forward):**
   $$\boldsymbol{\mu}_{t\mid t-1} = A \boldsymbol{\mu}_{t-1}, \qquad \Sigma_{t\mid t-1} = A \Sigma_{t-1} A^T + Q$$
2. **Update Step (Measurement Update — Gaussian Conditioning on $\mathbf{y}_t$):**
   Define the **innovation covariance** $S_t = C \Sigma_{t\mid t-1} C^T + R$ and the **Kalman Gain**:
   $$K_t = \Sigma_{t\mid t-1} C^T S_t^{-1}$$
   Then the updated posterior mean and covariance are:
   $$\boldsymbol{\mu}_t = \boldsymbol{\mu}_{t\mid t-1} + K_t\big(\mathbf{y}_t - C\boldsymbol{\mu}_{t\mid t-1}\big), \qquad \Sigma_t = (I - K_t C)\Sigma_{t\mid t-1}$$
**Intuition of $K_t$:** In 1D ($A=C=1$), $K_t = \frac{\sigma_{t\mid t-1}^2}{\sigma_{t\mid t-1}^2 + R}$. If sensor noise $R \to 0$, $K_t \to 1$ (trust the measurement completely!). If sensor noise $R \to \infty$, $K_t \to 0$ (ignore the broken sensor!).

---

## 3. Worked Numericals

### Numerical 1: 1D Kalman Filter Predict + Update Step
Let $A = 1, Q = 1, C = 1, R = 2$. Starting from $\mu_0 = 0, \sigma_0^2 = 1$, we observe $y_1 = 6$. Compute $\mu_1$ and $\sigma_1^2$.

**Solution:**
1. **Predict:** $\mu_{1\mid 0} = 1(0) = 0$, $\sigma_{1\mid 0}^2 = 1^2(1) + 1 = 2$.
2. **Kalman Gain:** $K_1 = \frac{\sigma_{1\mid 0}^2}{\sigma_{1\mid 0}^2 + R} = \frac{2}{2 + 2} = 0.5$.
3. **Update:**
   - $\mu_1 = 0 + 0.5(6 - 0) = \mathbf{3.0}$.
   - $\sigma_1^2 = (1 - 0.5)(2) = \mathbf{1.0}$.

---

## 4. Checklist
- [ ] Derive the Predict & Update equations of the Kalman Filter from Linear-Gaussian rules.
- [ ] Explain the role of Kalman Gain $K_t$ as a noise-weighted trust factor.
- [ ] Run [mod05_kalman_hmm_pytorch.py](mod05_kalman_hmm_pytorch.py) to verify the 1D/2D Kalman Filter.
