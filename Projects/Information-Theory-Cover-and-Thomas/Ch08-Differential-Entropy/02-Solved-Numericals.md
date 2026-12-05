# Chapter 8: Solved Numericals

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch08_diff_entropy.py](ch08_diff_entropy.py)

---

### Type 1: Differential Entropy & Maximum Entropy Check
**Problem:** Compare the differential entropy (in nats) of (a) $\operatorname{Unif}(-a, a)$, (b) $\mathcal{N}(0, \sigma^2)$, and (c) $\operatorname{Expo}(\lambda)$ when all three have the **same variance** $\sigma^2 = 1$.

**Solution:**
- **Gaussian ($\sigma^2 = 1$):** $h = \frac{1}{2}\ln(2\pi e \cdot 1) \approx \frac{1}{2}\ln(17.0795) \approx 1.4189$ nats (maximum!).
- **Uniform on $[-a, a]$:** $\operatorname{Var} = \frac{(2a)^2}{12} = \frac{a^2}{3} = 1 \implies a = \sqrt{3}$.
  $h = \ln(2\sqrt{3}) = \ln(\sqrt{12}) \approx 1.2425 < 1.4189$ nats.
- **Exponential ($\lambda$):** $\operatorname{Var} = \frac{1}{\lambda^2} = 1 \implies \lambda = 1$.
  $h = 1 - \ln \lambda = 1.0000 < 1.4189$ nats.

---

### Type 2: KL Divergence Between Two 1D Gaussians
**Problem:** Compute $D(\mathcal{N}(\mu_1, \sigma_1^2) \,\|\, \mathcal{N}(\mu_2, \sigma_2^2))$ in nats, and evaluate for $\mathcal{N}(1, 4)$ vs $\mathcal{N}(0, 1)$.

**Solution:**
Closed-form Gaussian KL:

$$
D(\mathcal{N}(\mu_1, \sigma_1^2) \,\|\, \mathcal{N}(\mu_2, \sigma_2^2)) = \ln\frac{\sigma_2}{\sigma_1} + \frac{\sigma_1^2 + (\mu_1 - \mu_2)^2}{2\sigma_2^2} - \frac{1}{2}
$$

For $\mu_1=1, \sigma_1^2=4$ ($\sigma_1=2$) and $\mu_2=0, \sigma_2^2=1$ ($\sigma_2=1$):

$$
D = \ln\frac{1}{2} + \frac{4 + 1^2}{2(1)} - \frac{1}{2} = -\ln 2 + 2.5 - 0.5 = 2 - \ln 2 \approx 1.3069 \text{ nats}
$$
