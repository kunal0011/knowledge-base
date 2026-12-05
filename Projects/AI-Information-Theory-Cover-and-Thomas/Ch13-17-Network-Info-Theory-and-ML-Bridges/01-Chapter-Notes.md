# Chapters 13–17: Complexity, Network Info Theory & Deep ML/LLM/RLHF Bridges

> **Reference:** Cover & Thomas, *Elements of Information Theory*, Ch. 13–17  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch13_17_ml_bridges.py](ch13_17_ml_bridges.py)

---

## 1. Universal Source Coding & Kolmogorov Complexity (Ch. 13–14)

- **Lempel–Ziv (LZ77/LZ78):** Compresses any stationary ergodic source down to its true entropy rate $H(\mathcal{X})$ **without knowing the source probabilities in advance**!
- **Kolmogorov Complexity $K(x)$:** Length of the shortest computer program that outputs string $x$. For random strings, $K(x) \approx |x|$ (incompressible); expected Kolmogorov complexity equals Shannon Entropy $\mathbb{E}[K(X)] \approx H(X)$!

---

## 2. Exact Math Behind Modern ML, LLMs, VAEs & RLHF/GRPO

### 1. Cross-Entropy Loss & Perplexity (LLMs)
Given true next-token distribution $p$ and autoregressive LLM $q_\theta(x_t \mid x_{<t})$:

$$
\mathcal{L}_{\text{CE}}(\theta) = H(p, q_\theta) = H(p) + D_{\text{KL}}(p \| q_\theta), \qquad \text{Perplexity (PPL)} = \exp(\mathcal{L}_{\text{CE}}^{\text{nats}}) = 2^{H_2(p, q_\theta)}
$$

*Intuition:* Perplexity is the **effective branching factor** — a model with $\text{PPL} = 8$ is as uncertain at each token as choosing uniformly among $8$ equally likely tokens!

### 2. Variational Autoencoders (VAE ELBO)
We want to maximize $\log p_\theta(x)$ (intractable marginal over latent $z$). For *any* encoder $q_\phi(z \mid x)$:

$$
\log p_\theta(x) = \underbrace{\mathbb{E}_{q_\phi(z \mid x)}[\log p_\theta(x \mid z)] - D_{\text{KL}}\big(q_\phi(z \mid x) \,\|\, p(z)\big)}_{\text{ELBO}(\theta, \phi)} + \underbrace{D_{\text{KL}}\big(q_\phi(z \mid x) \,\|\, p_\theta(z \mid x)\big)}_{\ge 0}
$$

Maximizing the **ELBO** pushes reconstruction up while keeping latent codes close to prior $p(z)$ (bits-back coding!).

### 3. RLHF / DPO / GRPO KL-Regularized Objective & Closed-Form Gibbs Policy
In LLM post-training (PPO-RLHF, DPO, GRPO), we maximize reward $r(x, y)$ while staying close to reference policy $\pi_{\text{ref}}$:

$$
\max_{\pi} \; \mathbb{E}_{y \sim \pi(\cdot \mid x)}[r(x, y)] - \beta \, D_{\text{KL}}\big(\pi(\cdot \mid x) \,\|\, \pi_{\text{ref}}(\cdot \mid x)\big)
$$

**Exact Closed-Form Solution (MaxEnt / Variational Calculus):**
Rewrite the objective as $-\beta \, D_{\text{KL}}\!\left(\pi(\cdot \mid x) \,\Big\|\, \frac{1}{Z(x)} \pi_{\text{ref}}(\cdot \mid x) e^{r(x,y)/\beta}\right) + \beta \log Z(x)$!
Because $D_{\text{KL}} \ge 0$ with equality iff the two distributions match, the **unique optimal policy** is the Gibbs/Boltzmann-tilted reference policy:

$$
\pi^*(y \mid x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) \exp\!\left(\frac{r(x, y)}{\beta}\right)
$$

*(Solving for $r(x, y) = \beta \log \frac{\pi^*(y|x)}{\pi_{\text{ref}}(y|x)} + \beta \log Z(x)$ directly yields the **DPO loss** by canceling $Z(x)$ between chosen $y_w$ and rejected $y_l$!)*

---

## 3. Step-by-Step "Trivial" Details Explained

- **Why does $Z(x)$ cancel in DPO?**
  In Bradley–Terry preference modeling, $P(y_w \succ y_l \mid x) = \sigma(r(x, y_w) - r(x, y_l))$. Substituting $r(x, y) = \beta \log \frac{\pi^*(y|x)}{\pi_{\text{ref}}(y|x)} + \beta \log Z(x)$, the $\beta \log Z(x)$ term depends **only on prompt $x$**, so it subtracts out completely in $r(x, y_w) - r(x, y_l)$!
