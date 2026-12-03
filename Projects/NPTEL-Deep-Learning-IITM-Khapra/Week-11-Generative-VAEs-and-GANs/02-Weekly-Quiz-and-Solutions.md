# Week 11: Weekly Quiz & Detailed Solutions

> **Topic:** VAEs, ELBO, Reparameterization Trick, GANs, Optimal Discriminator  
> **Instructions:** Solve all 6 questions before expanding the solutions.

---

### Question 1
In a **Variational Autoencoder (VAE)**, what is the exact gap $\log p_\theta(\mathbf{x}) - \text{ELBO}(\theta, \phi; \mathbf{x})$?
- (A) $D_{\text{KL}}(q_\phi(\mathbf{z} \mid \mathbf{x}) \| \mathcal{N}(0, I))$
- (B) $D_{\text{KL}}(q_\phi(\mathbf{z} \mid \mathbf{x}) \| p_\theta(\mathbf{z} \mid \mathbf{x}))$
- (C) $D_{\text{JS}}(p_{\text{data}} \| p_g)$
- (D) Always equal to $0$

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
From the ELBO identity:

$$
\log p_\theta(\mathbf{x}) = \text{ELBO}(\theta, \phi; \mathbf{x}) + D_{\text{KL}}\big(q_\phi(\mathbf{z} \mid \mathbf{x}) \,\|\, p_\theta(\mathbf{z} \mid \mathbf{x})\big)
$$

Thus, maximizing the ELBO with respect to $\phi$ simultaneously pushes the variational posterior $q_\phi(\mathbf{z} \mid \mathbf{x})$ closer to the intractable true posterior $p_\theta(\mathbf{z} \mid \mathbf{x})$!

</details>

---

### Question 2
Why is the **Reparameterization Trick** ($\mathbf{z} = \boldsymbol{\mu} + \boldsymbol{\sigma} \odot \boldsymbol{\epsilon}$, $\boldsymbol{\epsilon} \sim \mathcal{N}(0, I)$) needed to train a VAE with backpropagation?
- (A) Because $\mathcal{N}(0, I)$ cannot be sampled in PyTorch.
- (B) Because stochastic sampling $\mathbf{z} \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\sigma}^2)$ is non-differentiable w.r.t. $\boldsymbol{\mu}, \boldsymbol{\sigma}$; moving randomness into $\boldsymbol{\epsilon}$ makes $\mathbf{z}$ a deterministic differentiable function of $\boldsymbol{\mu}$ and $\boldsymbol{\sigma}$.
- (C) Because it eliminates the KL divergence term from the ELBO.
- (D) Because it converts a VAE into a GAN.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Without reparameterization, gradients cannot pass back through the random sampling operation to update encoder parameters $\phi$. Expressing $\mathbf{z} = \boldsymbol{\mu}_\phi(\mathbf{x}) + \boldsymbol{\sigma}_\phi(\mathbf{x}) \odot \boldsymbol{\epsilon}$ puts the stochastic node $\boldsymbol{\epsilon}$ on a side branch with no trainable parameters, enabling standard backprop through $\boldsymbol{\mu}_\phi$ and $\boldsymbol{\sigma}_\phi$.

</details>

---

### Question 3 (Numerical)
A 1D VAE encoder predicts $\mu = 2.0$ and $\sigma = 1.0$ for a sample $\mathbf{x}$, with standard normal prior $p(z) = \mathcal{N}(0, 1)$. Compute the KL divergence term $D_{\text{KL}}(q(z \mid \mathbf{x}) \| p(z))$.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`2.0`**

**Step-by-Step Explanation:**
Using $D_{\text{KL}} = \frac{1}{2}(\mu^2 + \sigma^2 - \ln(\sigma^2) - 1)$:

$$
D_{\text{KL}} = \frac{1}{2}\big(2.0^2 + 1.0^2 - \ln(1.0) - 1\big) = \frac{1}{2}(4 + 1 - 0 - 1) = \frac{4}{2} = 2.0 \text{ nats}
$$

</details>

---

### Question 4 (Numerical)
In a GAN, at a point $\mathbf{x}$ we have $p_{\text{data}}(\mathbf{x}) = 0.2$ and $p_g(\mathbf{x}) = 0.8$. What is the output of the **optimal discriminator** $D_G^*(\mathbf{x})$?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`0.2`**

**Step-by-Step Explanation:**

$$
D_G^*(\mathbf{x}) = \frac{p_{\text{data}}(\mathbf{x})}{p_{\text{data}}(\mathbf{x}) + p_g(\mathbf{x})} = \frac{0.2}{0.2 + 0.8} = \frac{0.2}{1.0} = 0.2
$$

Because $p_g(\mathbf{x})$ is $4\times$ higher than $p_{\text{data}}(\mathbf{x})$, the optimal detective assigns only $20\%$ probability that $\mathbf{x}$ is real.

</details>

---

### Question 5
In practice, when training a GAN generator $G$, we minimize $-\log D(G(\mathbf{z}))$ instead of $\log(1 - D(G(\mathbf{z})))$. Why?
- (A) Because $\log(1 - D(G(\mathbf{z})))$ has vanishing gradients early in training when $D$ easily rejects fake samples ($D(G(\mathbf{z})) \approx 0$).
- (B) Because $-\log D(G(\mathbf{z}))$ does not require backpropagating through $D$.
- (C) Because $\log(1 - D)$ is undefined for $D \in (0, 1)$.
- (D) Because it eliminates mode collapse completely.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(A)**

**Step-by-Step Explanation:**
Early in training, $G$ produces poor samples so $D(G(\mathbf{z})) \approx 0$. Near $y = 0$, $\log(1 - y)$ is flat (derivative $\frac{-1}{1-y} \approx -1$ while $D$'s sigmoid saturates at $0$), giving tiny gradients. By contrast, $-\log(y)$ has steep slope $-1/y \to -\infty$ near $y=0$, providing strong gradients (**Non-Saturating GAN loss**).

</details>

---

### Question 6
What is **Mode Collapse** in GANs?
- (A) The discriminator predicts $0.5$ everywhere before training starts.
- (B) The generator maps all latent vectors $\mathbf{z}$ to only a few high-scoring outputs (e.g., generating only digit "3" instead of all 10 digits) to fool $D$, failing to cover the full data diversity.
- (C) The VAE encoder collapses to $\mathcal{N}(0, I)$.
- (D) The learning rate decays to zero.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Because the generator is only rewarded for producing *plausible* samples (precision) and not explicitly penalized for missing parts of $p_{\text{data}}$ (recall), $G$ can collapse onto a few modes where $D$ is temporarily weak.

</details>
