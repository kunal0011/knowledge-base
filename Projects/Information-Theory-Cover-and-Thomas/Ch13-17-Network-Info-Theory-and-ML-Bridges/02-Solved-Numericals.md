# Chapters 13–17: Solved Numericals (ML, VAE & RLHF/GRPO)

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch13_17_ml_bridges.py](ch13_17_ml_bridges.py)

---

### Type 1: LLM Cross-Entropy Loss & Perplexity
**Problem:** On a validation set, an LLM assigns probabilities $[0.5, 0.25, 0.25, 0.5]$ to 4 ground-truth tokens. Compute average Cross-Entropy (in nats and bits) and Perplexity.

**Solution:**
- Bits: $\frac{1}{4}(1 + 2 + 2 + 1) = 1.5$ bits/token.
- Nats: $1.5 \ln 2 \approx 1.0397$ nats/token.
- Perplexity: $2^{1.5} = \sqrt{8} \approx 2.8284$ (effective branching factor of $\approx 2.83$ choices/token).

---

### Type 2: VAE ELBO Decomposition
**Problem:** For 1D latent $z$, encoder is $q(z \mid x) = \mathcal{N}(1, 0.25)$ ($\mu=1, \sigma^2=0.25$) and prior is $p(z) = \mathcal{N}(0, 1)$. Expected reconstruction log-likelihood is $\mathbb{E}_q[\log p(x \mid z)] = -2.0$ nats. Compute the ELBO.

**Solution:**
1. Closed-form KL between $q = \mathcal{N}(\mu, \sigma^2)$ and $\mathcal{N}(0, 1)$:

$$
D_{\text{KL}}(q \| p) = \frac{1}{2}\big(\mu^2 + \sigma^2 - 1 - \ln \sigma^2\big) = \frac{1}{2}\big(1 + 0.25 - 1 - \ln(0.25)\big) = \frac{1}{2}(0.25 + 1.3863) \approx 0.8181 \text{ nats}
$$

2. $\text{ELBO} = -2.0 - 0.8181 = -2.8181$ nats.

---

### Type 3: RLHF Optimal Gibbs Policy $\pi^*$
**Problem:** For prompt $x$, reference policy $\pi_{\text{ref}}$ gives probabilities $[0.5, 0.5]$ to responses $(y_1, y_2)$ with rewards $r = [0, 2]$ and KL weight $\beta = 1$. Compute the exact optimal RLHF policy $\pi^*$, $D_{\text{KL}}(\pi^* \| \pi_{\text{ref}})$, and optimal KL-regularized objective value.

**Solution:**
- Unnormalized weights: $\pi_{\text{ref}}(y_i) e^{r_i / \beta} = [0.5 e^0, \; 0.5 e^2] = [0.5, \; 3.6945]$.
- Partition function $Z = 0.5 + 3.6945 = 4.1945$.
- Optimal policy: $\pi^* = \left[\frac{0.5}{4.1945}, \; \frac{3.6945}{4.1945}\right] \approx [0.1192, \; 0.8808]$!
- Optimal objective $= \beta \ln Z = \ln(4.1945) \approx 1.4338$ (compare to $\pi_{\text{ref}}$ which gets $1.0000$!).
