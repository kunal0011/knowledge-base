# Module 02: MCMC — Detailed Balance, Metropolis-Hastings, Gibbs, and Hamiltonian Monte Carlo (HMC / NUTS)

> **Book:** Kevin P. Murphy, *Probabilistic Machine Learning: Advanced Topics* (Vol. 2, MIT Press, 2023), Part II (Monte Carlo & MCMC: Ch. 11–12)  
> **Companion Lab:** [mod02_mcmc_hmc_pytorch.py](mod02_mcmc_hmc_pytorch.py)

---

## 1. Intuition & Engineering Motivation

Variational Inference is fast but biased (trapped inside $\mathcal{Q}$). **Markov Chain Monte Carlo (MCMC)** is the gold standard when you need **asymptotically exact** samples from an unnormalized target posterior $\pi(\mathbf{x}) = \frac{\tilde{\pi}(\mathbf{x})}{Z}$ without ever computing the intractable partition function $Z$!

Why did classical **Random-Walk Metropolis-Hastings (MH)** fail on 1,000-dimensional posteriors, and how did **Hamiltonian Monte Carlo (HMC)** & **NUTS** fix it?
- In $D$ dimensions, probability mass concentrates in a thin shell called the **Typical Set** (where volume $\propto r^{D-1}$ balances density $\propto e^{-r^2/2}$).
- A blind isotropic random walk almost always jumps *out* of this thin shell, forcing tiny $O(1/\sqrt{D})$ step sizes and $O(D^2)$ diffusive mixing!
- **HMC** introduces auxiliary momentum $\mathbf{p}$ and uses **gradients** $\nabla_{\mathbf{x}} \log \tilde{\pi}(\mathbf{x})$ to glide smoothly along the typical set via Hamiltonian physics!

---

## 2. Rigorous Mathematical Formulations & Complete Derivations

### 2.1 Stationary Distributions & Detailed Balance
A Markov chain with transition kernel $T(\mathbf{x} \to \mathbf{x}')$ leaves $\pi$ stationary iff $\int \pi(\mathbf{x}) T(\mathbf{x} \to \mathbf{x}')\, d\mathbf{x} = \pi(\mathbf{x}')$. A **sufficient** condition is **Detailed Balance (Reversibility)**:

$$
\pi(\mathbf{x}) T(\mathbf{x} \to \mathbf{x}') = \pi(\mathbf{x}') T(\mathbf{x}' \to \mathbf{x})
$$

*(Proof: integrate both sides over $\mathbf{x}$ and use $\int T(\mathbf{x}' \to \mathbf{x})\, d\mathbf{x} = 1$!)*

### 2.2 Metropolis-Hastings (MH) Acceptance Rule & Gibbs Sampling
Write $T(\mathbf{x} \to \mathbf{x}') = q(\mathbf{x}' \mid \mathbf{x}) \alpha(\mathbf{x}, \mathbf{x}')$ for $\mathbf{x}' \neq \mathbf{x}$. Detailed balance requires:

$$
\frac{\alpha(\mathbf{x}, \mathbf{x}')}{\alpha(\mathbf{x}', \mathbf{x})} = \frac{\pi(\mathbf{x}')\, q(\mathbf{x} \mid \mathbf{x}')}{\pi(\mathbf{x})\, q(\mathbf{x}' \mid \mathbf{x})} = \frac{\tilde{\pi}(\mathbf{x}')\, q(\mathbf{x} \mid \mathbf{x}')}{\tilde{\pi}(\mathbf{x})\, q(\mathbf{x}' \mid \mathbf{x})}
$$

Setting $\alpha(\mathbf{x}, \mathbf{x}') = \min\Big(1,\; \frac{\tilde{\pi}(\mathbf{x}') q(\mathbf{x} \mid \mathbf{x}')}{\tilde{\pi}(\mathbf{x}) q(\mathbf{x}' \mid \mathbf{x})}\Big)$ satisfies Detailed Balance **and** maximizes acceptance rate (Peskun's Theorem). Notice $Z$ cancels!
- **Gibbs Sampling Special Case:** Propose $x_j' \sim p(x_j' \mid \mathbf{x}_{-j})$ (exact full conditional). Substituting $q(\mathbf{x}' \mid \mathbf{x}) = p(x_j' \mid \mathbf{x}_{-j})$ into the MH ratio yields $\alpha(\mathbf{x}, \mathbf{x}') \equiv \mathbf{1}$ (**zero rejections!**).

### 2.3 Hamiltonian Monte Carlo (HMC), Liouville's Theorem & Leapfrog
Augment state $\mathbf{x} \in \mathbb{R}^D$ with momentum $\mathbf{p} \sim \mathcal{N}(\mathbf{0}, M)$, defining total energy (Hamiltonian):

$$
H(\mathbf{x}, \mathbf{p}) = U(\mathbf{x}) + K(\mathbf{p}), \qquad U(\mathbf{x}) = -\log \tilde{\pi}(\mathbf{x}), \qquad K(\mathbf{p}) = \frac{1}{2}\mathbf{p}^T M^{-1} \mathbf{p}
$$

Hamilton's ODEs evolve $(\mathbf{x}, \mathbf{p})$ over fictitious time $t$:

$$
\frac{d\mathbf{x}}{dt} = \nabla_{\mathbf{p}} H = M^{-1}\mathbf{p}, \qquad \frac{d\mathbf{p}}{dt} = -\nabla_{\mathbf{x}} H = -\nabla_{\mathbf{x}} U(\mathbf{x})
$$

**Three Properties of Exact Hamiltonian Flow:**
1. **Energy Conservation:** $\frac{dH}{dt} = \nabla_{\mathbf{x}} H^T \dot{\mathbf{x}} + \nabla_{\mathbf{p}} H^T \dot{\mathbf{p}} = 0$.
2. **Volume Preservation (Liouville's Theorem):** $\nabla \cdot (\dot{\mathbf{x}}, \dot{\mathbf{p}}) = 0 \implies |\det J| = 1$ (no Jacobian correction needed!).
3. **Time Reversibility:** Negating $\mathbf{p} \mapsto -\mathbf{p}$ reverses the trajectory identically.

**Leapfrog Integrator ($L$ steps of size $\epsilon$):**
Each step performs 3 shear maps (each with $\det J = 1$!):

$$
\mathbf{p}_{t + 1/2} = \mathbf{p}_t - \frac{\epsilon}{2}\nabla U(\mathbf{x}_t), \qquad \mathbf{x}_{t+1} = \mathbf{x}_t + \epsilon M^{-1}\mathbf{p}_{t+1/2}, \qquad \mathbf{p}_{t+1} = \mathbf{p}_{t+1/2} - \frac{\epsilon}{2}\nabla U(\mathbf{x}_{t+1})
$$

At the end of $L$ steps, negate $\mathbf{p}_L$ for reversibility and accept $(\mathbf{x}_L, -\mathbf{p}_L)$ with MH probability $\alpha = \min\big(1,\; \exp(H(\mathbf{x}_0, \mathbf{p}_0) - H(\mathbf{x}_L, -\mathbf{p}_L))\big)$.
- **NUTS (No-U-Turn Sampler, Hoffman & Gelman, 2014):** Automatically tunes trajectory length $L$ per step by building a recursive binary tree forward/backward until the trajectory starts turning back ($\langle \mathbf{x}_+ - \mathbf{x}_-, \mathbf{p}_+\rangle < 0$)! Used as the default engine in Stan, PyMC, and NumPyro (JAX)!

### 2.4 MCMC Convergence Diagnostics
- **Effective Sample Size (ESS):** $N_{\text{eff}} = \frac{N}{1 + 2\sum_{k=1}^\infty \rho_k}$ (discounts autocorrelated samples).
- **Split-$\hat{R}$ (Gelman-Rubin):** Compares between-chain variance vs. within-chain variance across multiple chains; require $\hat{R} < 1.01$ in production!

---

## 3. Worked Numericals

### Numerical 1: Metropolis-Hastings Acceptance Ratio
Target $\tilde{\pi}(x) = e^{-x^2/2}$, asymmetric proposal $q(x' \mid x) = \mathcal{N}(x';\; 0.5 x, 1)$. Current $x = 2$, proposed $x' = 0$. Compute $\alpha(2, 0)$.

**Solution:**
- $\tilde{\pi}(0) / \tilde{\pi}(2) = e^0 / e^{-2} = e^2$.
- $q(0 \mid 2) \propto e^{-(0 - 1)^2 / 2} = e^{-0.5}$, $q(2 \mid 0) \propto e^{-(2 - 0)^2 / 2} = e^{-2.0}$.
- Ratio: $e^2 \cdot \frac{e^{-2.0}}{e^{-0.5}} = e^{0.5} \approx 1.6487 \implies \alpha = \mathbf{1.0}$.

### Numerical 2: Effective Sample Size (ESS)
You draw $N = 10{,}000$ MCMC samples with lag-$k$ autocorrelations $\rho_1 = 0.8, \rho_2 = 0.6, \rho_3 = 0.4, \rho_4 = 0.2$ ($\rho_{k \ge 5} = 0$). Compute $N_{\text{eff}}$.

**Solution:**
$$1 + 2(0.8 + 0.6 + 0.4 + 0.2) = 1 + 2(2.0) = 5.0 \implies N_{\text{eff}} = \frac{10{,}000}{5.0} = \mathbf{2{,}000\text{ effective samples}}$$

---

## 4. Common Pitfalls & Summary Checklist

- **Pitfall 1 — Forgetting Momentum Resampling in HMC:** If you don't resample $\mathbf{p}_0 \sim \mathcal{N}(\mathbf{0}, M)$ at the start of every HMC iteration, the chain stays trapped on a single constant-energy contour $H(\mathbf{x}, \mathbf{p}) = E$ forever!
- **Checklist:** [ ] Prove Detailed Balance $\implies$ Stationarity; [ ] Write the 3 Leapfrog shear steps; [ ] Run [mod02_mcmc_hmc_pytorch.py](mod02_mcmc_hmc_pytorch.py).
