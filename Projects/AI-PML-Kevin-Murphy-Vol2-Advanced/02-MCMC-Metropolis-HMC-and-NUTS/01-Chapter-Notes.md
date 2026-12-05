# Module 02: MCMC — Detailed Balance, Metropolis-Hastings, Gibbs, and Hamiltonian Monte Carlo (HMC / NUTS)

| Attribute | Details |
| :--- | :--- |
| **Module** | [Vol. 2 Index](../README.md) |
| **Book Chapters** | Kevin P. Murphy, *Probabilistic Machine Learning: Advanced Topics* (Vol. 2, MIT Press, 2023), Part II (Ch. 11–12) |
| **Prerequisites** | [Module 01: VI & Laplace](../01-Variational-Inference-and-CAVI/01-Chapter-Notes.md), [Stat 110 Probability](../../AI-Probability-Blitzstein-Hwang-Stat110/README.md) |
| **Companion Lab** | [mod02_mcmc_hmc_pytorch.py](mod02_mcmc_hmc_pytorch.py) |
| **Quiz & Solutions** | [02-Quiz-and-Solutions.md](02-Quiz-and-Solutions.md) |
| **Key Concepts** | Typical Set, Detailed Balance, Metropolis-Hastings, Gibbs Sampling, HMC, Leapfrog Symplectic Integrator, NUTS, ESS & Split-$\hat{R}$ |

---

## 1. Chapter Overview & Visual Architecture

While Variational Inference (Module 01) is fast and deterministic, it is permanently biased by the chosen variational family $\mathcal{Q}$. Markov Chain Monte Carlo (MCMC) constructs an ergodic Markov chain whose stationary distribution equals the exact target posterior $\pi(\mathbf{x}) = \tilde{\pi}(\mathbf{x}) / Z$ without ever evaluating $Z$. Hamiltonian Monte Carlo (HMC) and NUTS exploit target gradients $\nabla_{\mathbf{x}} \log \tilde{\pi}(\mathbf{x})$ to traverse high-dimensional typical sets without diffusive random-walk behavior.

```mermaid
flowchart LR
    X0["State x_t and Momentum p_0 ~ N(0, M)"] --> LF["L Leapfrog Steps (dt = eps)"]
    LF --> Rev["Negate Momentum (x_L, -p_L)"]
    Rev --> MH["MH Accept/Reject via exp(H_0 - H_L)"]
    MH -->|"Accept"| Next["x_{t+1} = x_L"]
    MH -->|"Reject"| Stay["x_{t+1} = x_t"]
    Next --> Resample["Resample p_0 for Next Iteration"]
    Stay --> Resample
```

---

## 2. Beginner Intuition ("Why This Exists")

Variational Inference is fast but biased (trapped inside $\mathcal{Q}$). **Markov Chain Monte Carlo (MCMC)** is the gold standard when you need **asymptotically exact** samples from an unnormalized target posterior $\pi(\mathbf{x}) = \frac{\tilde{\pi}(\mathbf{x})}{Z}$ without ever computing the intractable partition function $Z$.

Why did classical **Random-Walk Metropolis-Hastings (MH)** fail on 1,000-dimensional posteriors, and how did **Hamiltonian Monte Carlo (HMC)** & **NUTS** fix it?
- In $D$ dimensions, probability mass concentrates in a thin shell called the **Typical Set** (where volume $\propto r^{D-1}$ balances density $\propto e^{-r^2/2}$).
- A blind isotropic random walk almost always jumps *out* of this thin shell, forcing tiny $O(1/\sqrt{D})$ step sizes and $O(D^2)$ diffusive mixing.
- **HMC** introduces auxiliary momentum $\mathbf{p} \in \mathbb{R}^D$ and uses **gradients** $\nabla_{\mathbf{x}} \log \tilde{\pi}(\mathbf{x})$ to glide smoothly along the typical set via Hamiltonian physics.

---

## 3. Core Mathematics & Derivations

### 3.1 Stationary Distributions & Detailed Balance

A Markov chain with transition kernel $T(\mathbf{x} \to \mathbf{x}')$ leaves $\pi$ stationary iff $\int \pi(\mathbf{x}) T(\mathbf{x} \to \mathbf{x}')\, d\mathbf{x} = \pi(\mathbf{x}')$. A **sufficient** condition is **Detailed Balance (Reversibility)**:

$$
\pi(\mathbf{x}) T(\mathbf{x} \to \mathbf{x}') = \pi(\mathbf{x}') T(\mathbf{x}' \to \mathbf{x})
$$

*(Proof: integrate both sides over $\mathbf{x}$ and use $\int T(\mathbf{x}' \to \mathbf{x})\, d\mathbf{x} = 1$.)*

### 3.2 Metropolis-Hastings (MH) Acceptance Rule & Gibbs Sampling

Write $T(\mathbf{x} \to \mathbf{x}') = q(\mathbf{x}' \mid \mathbf{x}) \alpha(\mathbf{x}, \mathbf{x}')$ for $\mathbf{x}' \neq \mathbf{x}$. Detailed balance requires:

$$
\frac{\alpha(\mathbf{x}, \mathbf{x}')}{\alpha(\mathbf{x}', \mathbf{x})} = \frac{\pi(\mathbf{x}')\, q(\mathbf{x} \mid \mathbf{x}')}{\pi(\mathbf{x})\, q(\mathbf{x}' \mid \mathbf{x})} = \frac{\tilde{\pi}(\mathbf{x}')\, q(\mathbf{x} \mid \mathbf{x}')}{\tilde{\pi}(\mathbf{x})\, q(\mathbf{x}' \mid \mathbf{x})}
$$

Setting $\alpha(\mathbf{x}, \mathbf{x}') = \min\Big(1,\; \frac{\tilde{\pi}(\mathbf{x}') q(\mathbf{x} \mid \mathbf{x}')}{\tilde{\pi}(\mathbf{x}) q(\mathbf{x}' \mid \mathbf{x})}\Big)$ satisfies Detailed Balance **and** maximizes acceptance rate (Peskun's Theorem). Notice $Z$ cancels.
- **Gibbs Sampling Special Case:** Propose $x_j' \sim p(x_j' \mid \mathbf{x}_{-j})$ (exact full conditional). Substituting $q(\mathbf{x}' \mid \mathbf{x}) = p(x_j' \mid \mathbf{x}_{-j})$ into the MH ratio yields $\alpha(\mathbf{x}, \mathbf{x}') \equiv \mathbf{1}$ (**zero rejections**).

### 3.3 Hamiltonian Monte Carlo (HMC), Liouville's Theorem & Leapfrog

Augment state $\mathbf{x} \in \mathbb{R}^D$ with momentum $\mathbf{p} \sim \mathcal{N}(\mathbf{0}, M)$ ($\mathbf{p} \in \mathbb{R}^D$, mass matrix $M \in \mathbb{R}^{D \times D}$), defining total energy (Hamiltonian):

$$
H(\mathbf{x}, \mathbf{p}) = U(\mathbf{x}) + K(\mathbf{p}), \qquad U(\mathbf{x}) = -\log \tilde{\pi}(\mathbf{x}), \qquad K(\mathbf{p}) = \frac{1}{2}\mathbf{p}^T M^{-1} \mathbf{p}
$$

Hamilton's ODEs evolve $(\mathbf{x}, \mathbf{p}) \in \mathbb{R}^{2D}$ over fictitious time $t$:

$$
\frac{d\mathbf{x}}{dt} = \nabla_{\mathbf{p}} H = M^{-1}\mathbf{p}, \qquad \frac{d\mathbf{p}}{dt} = -\nabla_{\mathbf{x}} H = -\nabla_{\mathbf{x}} U(\mathbf{x})
$$

**Three Properties of Exact Hamiltonian Flow:**
1. **Energy Conservation:** $\frac{dH}{dt} = \nabla_{\mathbf{x}} H^T \dot{\mathbf{x}} + \nabla_{\mathbf{p}} H^T \dot{\mathbf{p}} = 0$.
2. **Volume Preservation (Liouville's Theorem):** $\nabla \cdot (\dot{\mathbf{x}}, \dot{\mathbf{p}}) = 0 \implies |\det J| = 1$ (no Jacobian correction needed).
3. **Time Reversibility:** Negating $\mathbf{p} \mapsto -\mathbf{p}$ reverses the trajectory identically.

**Leapfrog Integrator ($L$ steps of size $\epsilon$):**
Each step performs 3 shear maps (each with $\det J = 1$):

$$
\mathbf{p}_{t + 1/2} = \mathbf{p}_t - \frac{\epsilon}{2}\nabla U(\mathbf{x}_t), \qquad \mathbf{x}_{t+1} = \mathbf{x}_t + \epsilon M^{-1}\mathbf{p}_{t+1/2}, \qquad \mathbf{p}_{t+1} = \mathbf{p}_{t+1/2} - \frac{\epsilon}{2}\nabla U(\mathbf{x}_{t+1})
$$

At the end of $L$ steps, negate $\mathbf{p}_L$ for reversibility and accept $(\mathbf{x}_L, -\mathbf{p}_L)$ with MH probability $\alpha = \min\big(1,\; \exp(H(\mathbf{x}_0, \mathbf{p}_0) - H(\mathbf{x}_L, -\mathbf{p}_L))\big)$.
- **NUTS (No-U-Turn Sampler, Hoffman & Gelman, 2014):** Automatically tunes trajectory length $L$ per step by building a recursive binary tree forward/backward until the trajectory starts turning back ($\langle \mathbf{x}_+ - \mathbf{x}_-, \mathbf{p}_+\rangle < 0$). Used as the default engine in Stan, PyMC, and NumPyro (JAX).

### 3.4 MCMC Convergence Diagnostics

- **Effective Sample Size (ESS):** $N_{\text{eff}} = \frac{N}{1 + 2\sum_{k=1}^\infty \rho_k}$ (discounts autocorrelated samples).
- **Split-$\hat{R}$ (Gelman-Rubin):** Compares between-chain variance vs. within-chain variance across multiple chains; require $\hat{R} < 1.01$ in production.

### 3.5 Worked Numericals

**Numerical 1 — Metropolis-Hastings Acceptance Ratio:** Target $\tilde{\pi}(x) = e^{-x^2/2}$, asymmetric proposal $q(x' \mid x) = \mathcal{N}(x';\; 0.5 x, 1)$. Current $x = 2$, proposed $x' = 0$. Compute $\alpha(2, 0)$.
- $\tilde{\pi}(0) / \tilde{\pi}(2) = e^0 / e^{-2} = e^2$.
- $q(0 \mid 2) \propto e^{-(0 - 1)^2 / 2} = e^{-0.5}$, $q(2 \mid 0) \propto e^{-(2 - 0)^2 / 2} = e^{-2.0}$.
- Ratio: $e^2 \cdot \frac{e^{-2.0}}{e^{-0.5}} = e^{0.5} \approx 1.6487 \implies \alpha = \mathbf{1.0}$.

**Numerical 2 — Effective Sample Size (ESS):** You draw $N = 10{,}000$ MCMC samples with lag-$k$ autocorrelations $\rho_1 = 0.8, \rho_2 = 0.6, \rho_3 = 0.4, \rho_4 = 0.2$ ($\rho_{k \ge 5} = 0$). Compute $N_{\text{eff}}$.

$$
1 + 2(0.8 + 0.6 + 0.4 + 0.2) = 1 + 2(2.0) = 5.0 \implies N_{\text{eff}} = \frac{10{,}000}{5.0} = \mathbf{2{,}000\text{ effective samples}}
$$

---

## 4. Algorithms, Failure Modes & Edge Cases

### HMC Sampling Loop
1. Sample fresh momentum $\mathbf{p}_0 \sim \mathcal{N}(\mathbf{0}, M)$.
2. Run $L$ Leapfrog steps with step size $\epsilon$ from $(\mathbf{x}_t, \mathbf{p}_0)$ to obtain $(\mathbf{x}_L, \mathbf{p}_L)$, then negate $\mathbf{p}_L \leftarrow -\mathbf{p}_L$.
3. Compute $\alpha = \min(1, \exp(H(\mathbf{x}_t, \mathbf{p}_0) - H(\mathbf{x}_L, -\mathbf{p}_L)))$.
4. With probability $\alpha$, set $\mathbf{x}_{t+1} = \mathbf{x}_L$; otherwise $\mathbf{x}_{t+1} = \mathbf{x}_t$.

### Failure Modes & Numerical Caveats
- **Forgetting Momentum Resampling in HMC:** If you do not resample $\mathbf{p}_0 \sim \mathcal{N}(\mathbf{0}, M)$ at the start of every HMC iteration, the chain stays trapped on a single constant-energy contour $H(\mathbf{x}, \mathbf{p}) = E$ forever.
- **Divergent Transitions ($\epsilon$ Too Large):** In regions of high curvature (e.g., Neal's funnel), a fixed $\epsilon$ causes the Leapfrog integrator's energy error $|H_L - H_0|$ to blow up, rejecting proposals and biasing estimates; reparameterize (non-centered) or reduce $\epsilon$ (target acceptance $\approx 0.8$).
- **Multimodal Isolation:** HMC explores a single connected typical set efficiently but struggles to jump across wide, zero-density valleys between isolated modes; combine with parallel tempering or annealed proposals.

---

## 5. Lab & Companion Walkthrough

- **PyTorch Lab ([mod02_mcmc_hmc_pytorch.py](mod02_mcmc_hmc_pytorch.py)):**
  - `hmc_sample()` implements HMC with the 3-step Leapfrog integrator on a strongly correlated 2D Gaussian ($\rho = 0.8$), verifying high acceptance rate and accurate posterior covariance recovery.
- **Quiz & Solutions ([02-Quiz-and-Solutions.md](02-Quiz-and-Solutions.md)):** Covers Leapfrog volume preservation and reversibility, asymmetric MH acceptance ratios, Gibbs sampling acceptance $\alpha \equiv 1$, and ESS calculations.

---

## 6. Summary, Key Takeaways & Navigation

- **Detailed Balance Guarantees Stationarity:** The MH acceptance ratio cancels the intractable partition function $Z$ while preserving $\pi(\mathbf{x})$.
- **Symplectic Integration Scales to High $D$:** HMC uses $\nabla_{\mathbf{x}} \log \tilde{\pi}(\mathbf{x})$ and volume-preserving Leapfrog steps ($\det J = 1$) to glide along the typical set.
- **Diagnostics Are Mandatory:** Always check Split-$\hat{R} < 1.01$ and Effective Sample Size $N_{\text{eff}}$ before trusting posterior summaries.

← [Previous: Module 01 — VI & Laplace](../01-Variational-Inference-and-CAVI/01-Chapter-Notes.md) | [Module Index](../README.md) | [Next: Module 03 — Normalizing Flows & VAEs](../03-Normalizing-Flows-and-VAEs/01-Chapter-Notes.md) →
