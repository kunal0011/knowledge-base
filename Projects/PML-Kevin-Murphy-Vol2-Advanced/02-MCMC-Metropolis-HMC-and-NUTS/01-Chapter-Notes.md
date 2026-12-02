# Module 02: MCMC — Detailed Balance, Metropolis-Hastings, Gibbs, and Hamiltonian Monte Carlo (HMC)

> **Book:** Kevin P. Murphy, *PML: Advanced Topics* (Vol. 2), Part II (Monte Carlo & MCMC)  
> **Companion Lab:** [mod02_mcmc_hmc_pytorch.py](mod02_mcmc_hmc_pytorch.py)

---

## 1. Key Intuition (Why MCMC & Why HMC?)

VI is fast but biased (constrained to $\mathcal{Q}$). **Markov Chain Monte Carlo (MCMC)** constructs an ergodic Markov chain whose **stationary distribution** $\pi(\mathbf{x})$ is the **exact** target posterior $p(\mathbf{x} \mid \mathcal{D})$, without ever needing the normalizing constant $Z$!
- **Metropolis-Hastings (MH):** Propose a random-walk jump $\mathbf{x}' \sim q(\mathbf{x}' \mid \mathbf{x})$ and accept with probability $\alpha$. *Flaw in high $d$:* Random walks explore diffusively ($O(d^2)$ steps to cross a $d$-dimensional mode)!
- **Hamiltonian Monte Carlo (HMC):** Augment position $\mathbf{x}$ with **momentum** $\mathbf{p} \sim \mathcal{N}(\mathbf{0}, M)$ and simulate frictionless physics on the potential energy $U(\mathbf{x}) = -\log \tilde{p}(\mathbf{x})$! Because total energy $H(\mathbf{x}, \mathbf{p}) = U(\mathbf{x}) + K(\mathbf{p})$ is conserved, HMC glides across the **typical set** for long distances with near-$100\%$ acceptance!

---

## 2. Rigorous Mathematical Formulations & Derivations

### 2.1 Detailed Balance & Proof of Metropolis-Hastings Acceptance Rule
A Markov chain with transition kernel $T(\mathbf{x} \to \mathbf{x}')$ has $\pi(\mathbf{x})$ as a stationary distribution if it satisfies **Detailed Balance (Reversibility)**:
$$\pi(\mathbf{x}) T(\mathbf{x} \to \mathbf{x}') = \pi(\mathbf{x}') T(\mathbf{x}' \to \mathbf{x})$$
*(Summing/integrating over $\mathbf{x}$ gives $\int \pi(\mathbf{x}) T(\mathbf{x} \to \mathbf{x}') d\mathbf{x} = \pi(\mathbf{x}') \int T(\mathbf{x}' \to \mathbf{x}) d\mathbf{x} = \pi(\mathbf{x}')$!)*

Write $T(\mathbf{x} \to \mathbf{x}') = q(\mathbf{x}' \mid \mathbf{x}) \alpha(\mathbf{x}, \mathbf{x}')$ for $\mathbf{x}' \neq \mathbf{x}$. Detailed balance requires:
$$\pi(\mathbf{x}) q(\mathbf{x}' \mid \mathbf{x}) \alpha(\mathbf{x}, \mathbf{x}') = \pi(\mathbf{x}') q(\mathbf{x} \mid \mathbf{x}') \alpha(\mathbf{x}', \mathbf{x}) \implies \frac{\alpha(\mathbf{x}, \mathbf{x}')}{\alpha(\mathbf{x}', \mathbf{x})} = \frac{\pi(\mathbf{x}') q(\mathbf{x} \mid \mathbf{x}')}{\pi(\mathbf{x}) q(\mathbf{x}' \mid \mathbf{x})}$$
To maximize acceptance rate while satisfying this ratio, set the **Metropolis-Hastings acceptance probability**:
$$\alpha(\mathbf{x}, \mathbf{x}') = \min\left(1,\;\; \frac{\tilde{\pi}(\mathbf{x}')\, q(\mathbf{x} \mid \mathbf{x}')}{\tilde{\pi}(\mathbf{x})\, q(\mathbf{x}' \mid \mathbf{x})}\right)$$
Crucially, any unknown normalizer $Z$ in $\pi(\mathbf{x}) = \tilde{\pi}(\mathbf{x})/Z$ **cancels in the ratio**!

### 2.2 Gibbs Sampling as a Special Case of MH ($\alpha \equiv 1$)
In **Gibbs Sampling**, we propose updating one coordinate $x_j' \sim p(x_j' \mid \mathbf{x}_{-j})$ while keeping $\mathbf{x}_{-j}' = \mathbf{x}_{-j}$. Plugging $q(\mathbf{x}' \mid \mathbf{x}) = p(x_j' \mid \mathbf{x}_{-j})$ into the MH ratio:
$$\frac{\pi(\mathbf{x}') q(\mathbf{x} \mid \mathbf{x}')}{\pi(\mathbf{x}) q(\mathbf{x}' \mid \mathbf{x})} = \frac{p(x_j' \mid \mathbf{x}_{-j}) p(\mathbf{x}_{-j}) \cdot p(x_j \mid \mathbf{x}_{-j})}{p(x_j \mid \mathbf{x}_{-j}) p(\mathbf{x}_{-j}) \cdot p(x_j' \mid \mathbf{x}_{-j})} = \mathbf{1}$$
Every Gibbs proposal is accepted with probability **1**!

### 2.3 Hamiltonian Monte Carlo (HMC) & Leapfrog Integrator
Define Hamiltonian $H(\mathbf{x}, \mathbf{p}) = U(\mathbf{x}) + K(\mathbf{p})$ with $U(\mathbf{x}) = -\log \tilde{\pi}(\mathbf{x})$ and $K(\mathbf{p}) = \frac{1}{2}\mathbf{p}^T M^{-1}\mathbf{p}$.
Hamilton's equations preserve both energy $H$ and phase-space volume (**Liouville's Theorem**, Jacobian determinant $= 1$):
$$\frac{d\mathbf{x}}{dt} = \nabla_{\mathbf{p}} H = M^{-1}\mathbf{p}, \qquad \frac{d\mathbf{p}}{dt} = -\nabla_{\mathbf{x}} H = -\nabla_{\mathbf{x}} U(\mathbf{x})$$
In discrete time, we use the **symplectic, time-reversible Leapfrog Integrator** (step size $\epsilon$, $L$ steps):
1. $\mathbf{p}(t + \frac{\epsilon}{2}) = \mathbf{p}(t) - \frac{\epsilon}{2}\nabla U(\mathbf{x}(t))$
2. $\mathbf{x}(t + \epsilon) = \mathbf{x}(t) + \epsilon M^{-1} \mathbf{p}(t + \frac{\epsilon}{2})$
3. $\mathbf{p}(t + \epsilon) = \mathbf{p}(t + \frac{\epsilon}{2}) - \frac{\epsilon}{2}\nabla U(\mathbf{x}(t + \epsilon))$
Because Leapfrog is exact volume-preserving ($\det J = 1$) and reversible (negating $\mathbf{p}$ retraces the path), the final MH correction uses **only the tiny discretization energy error** $\Delta H$:
$$\alpha = \min\Big(1,\; \exp\big(H(\mathbf{x}_0, \mathbf{p}_0) - H(\mathbf{x}_L, -\mathbf{p}_L)\big)\Big)$$

---

## 3. Worked Numericals

### Numerical 1: Metropolis-Hastings Acceptance Probability
Target unnormalized density is $\tilde{\pi}(x) = e^{-x^2 / 2}$ (standard normal). Using asymmetric proposal $q(x' \mid x) = \mathcal{N}(x';\; 0.5 x,\; 1)$, suppose current state is $x = 2.0$ and we propose $x' = 1.0$. Compute $\alpha(2.0, 1.0)$.

**Solution:**
1. Target ratio: $\frac{\tilde{\pi}(1.0)}{\tilde{\pi}(2.0)} = \frac{e^{-0.5}}{e^{-2.0}} = e^{1.5}$.
2. Proposal ratio:
   - $q(1.0 \mid 2.0) \propto \exp\big(-\frac{(1.0 - 1.0)^2}{2}\big) = e^0 = 1$.
   - $q(2.0 \mid 1.0) \propto \exp\big(-\frac{(2.0 - 0.5)^2}{2}\big) = e^{-1.125}$.
   - Ratio: $\frac{q(2.0 \mid 1.0)}{q(1.0 \mid 2.0)} = e^{-1.125}$.
3. Product: $e^{1.5} \cdot e^{-1.125} = e^{0.375} \approx 1.455 > 1 \implies \alpha = \min(1, 1.455) = \mathbf{1.0}$.

---

## 4. Checklist
- [ ] Prove that Detailed Balance implies $\pi$ is stationary and derive the MH acceptance ratio.
- [ ] Explain why Gibbs sampling has acceptance probability $1$ and why HMC uses Leapfrog.
- [ ] Run [mod02_mcmc_hmc_pytorch.py](mod02_mcmc_hmc_pytorch.py) to test HMC sampling on a 2D correlated Gaussian.
