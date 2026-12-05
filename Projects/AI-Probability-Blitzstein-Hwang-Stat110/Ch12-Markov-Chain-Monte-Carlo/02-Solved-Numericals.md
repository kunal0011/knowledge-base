# Chapter 12: Solved Numericals (All Problem Varieties)

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch12_mcmc.py](ch12_mcmc.py)

---

### Type 1: Metropolis-Hastings Acceptance Ratio
**Problem:** Target is $\pi(x) \propto e^{-x^2/2}$ ($\mathcal{N}(0, 1)$). Using symmetric proposal $y \sim \mathcal{N}(x, 1)$, suppose current state is $x = 2$ and proposal is $y = 1$. Find the acceptance probability $a(2, 1)$. What if $y = 3$?

**Solution:**
Because $q(x \mid y) = q(y \mid x)$:
- For $y = 1$: $\frac{\pi(1)}{\pi(2)} = \frac{e^{-1/2}}{e^{-4/2}} = e^{1.5} \approx 4.48 > 1 \implies a(2, 1) = \min(1, 4.48) = 1$ (always accept uphill moves!).
- For $y = 3$: $\frac{\pi(3)}{\pi(2)} = \frac{e^{-9/2}}{e^{-4/2}} = e^{-2.5} \approx 0.0821 \implies a(2, 3) = 0.0821$.

---

### Type 2: 2D Gibbs Sampler Update
**Problem:** Suppose $(X, Y)$ has bivariate normal $\mathcal{N}(0, \Sigma)$ with $\Sigma = \begin{bmatrix} 1 & \rho \\ \rho & 1 \end{bmatrix}$. Write the exact 2-step Gibbs sampler.

**Solution:**
From Gaussian conditioning:
- $X \mid Y = y \sim \mathcal{N}(\rho y, \, 1 - \rho^2)$
- $Y \mid X = x \sim \mathcal{N}(\rho x, \, 1 - \rho^2)$
Alternate sampling $x^{(t)} \sim \mathcal{N}(\rho y^{(t-1)}, 1-\rho^2)$ and $y^{(t)} \sim \mathcal{N}(\rho x^{(t)}, 1-\rho^2)$.
