# Chapters 19–20: Approximate Inference & Deep Generative Models

| Field | Details |
|---|---|
| **Module** | [Deep Learning — Goodfellow, Bengio & Courville](../README.md) |
| **Book Chapters** | Part III, Chapters 19–20 (Approximate Inference, Deep Generative Models) |
| **Prerequisites** | [Ch 16–18: Graphical Models, MCMC & Partition Functions](../Ch16-18-Structured-Probabilistic-Models-and-Inference/01-Chapter-Notes.md), [Information Theory](../../AI-Information-Theory-Cover-and-Thomas/README.md) |
| **Companion Lab** | [ch19_20_deep_gen.py](ch19_20_deep_gen.py) |
| **Solved Numericals** | [02-Solved-Numericals.md](02-Solved-Numericals.md) |
| **Key Concepts** | ELBO, EM algorithm, mean-field variational inference, mode-seeking reverse KL, DBNs vs. DBMs, VAEs (reparameterization trick), GANs, NADE / PixelRNN |

---

## 1. Chapter Overview & Visual Architecture

Chapters 19 and 20 conclude the book by tackling intractable posterior inference and deep generative modeling. Chapter 19 recasts posterior inference as optimization via Variational Inference (maximizing the ELBO) and Expectation-Maximization; Chapter 20 surveys the major families of deep generative models—Boltzmann hierarchies (DBN/DBM), Variational Autoencoders (VAEs), Generative Adversarial Networks (GANs), and exact-likelihood Autoregressive models (NADE/PixelRNN).

```mermaid
flowchart LR
    V["Observed v in R^d"] --> INF["Approximate Posterior q(h given v)"]
    INF -->|"Optimize ELBO(v, theta, q)"| H["Latent h in R^k"]
    H -->|"Decoder p(v given h; theta)"| V_REC["Reconstruction / Sample"]
    V -->|"Chain Rule: prod p(x_d given x_<d)"| AR["Autoregressive (NADE / PixelCNN): Exact Likelihood"]
    Z["Noise z ~ N(0, I)"] -->|"Generator G(z)"| D["Discriminator D(x) vs Real Data"]
```

---

## 2. Beginner Intuition ("Why This Exists")

- **Approximate Inference (Ch 19):** Even with a trained probabilistic model, computing the posterior $p(\mathbf{h} \mid \mathbf{v})$ is usually intractable. **Variational Inference** turns inference into optimization: pick a tractable family $q(\mathbf{h})$ (e.g., factorized **mean-field** $q(\mathbf{h}) = \prod_i q(h_i)$) and maximize the **ELBO** $\mathcal{L}(\mathbf{v}, \mathbf{\theta}, q)$.
- **Deep Generative Models (Ch 20):** Combine deep neural networks with probabilistic modeling — **Deep Belief Networks (DBNs)**, **Deep Boltzmann Machines (DBMs)**, **VAEs**, **GANs**, and **Autoregressive Networks (NADE / PixelRNN)**.

---

## 3. Core Mathematics & Derivations

### 3.1 EM & Variational Free Energy (ELBO)

For observed $\mathbf{v} \in \mathbb{R}^d$, latent $\mathbf{h} \in \mathbb{R}^k$, and variational distribution $q(\mathbf{h})$:

$$
\ln p(\mathbf{v}; \mathbf{\theta}) = \mathcal{L}(\mathbf{v}, \mathbf{\theta}, q) + D_{\text{KL}}\big(q(\mathbf{h}) \Vert p(\mathbf{h} \mid \mathbf{v}; \mathbf{\theta})\big),
$$

where $\mathcal{L}(\mathbf{v}, \mathbf{\theta}, q) = \mathbb{E}_{\mathbf{h} \sim q}[\ln p(\mathbf{v}, \mathbf{h}; \mathbf{\theta})] + H(q)$.
- **EM Algorithm:**
  - **E-step:** Maximize $\mathcal{L}$ w.r.t. $q$ (setting $q(\mathbf{h}) = p(\mathbf{h} \mid \mathbf{v}; \mathbf{\theta})$ when exact, or mean-field updates otherwise).
  - **M-step:** Maximize $\mathcal{L}$ w.r.t. $\mathbf{\theta}$ for fixed $q$.

### 3.2 Mean-Field Coordinate Ascent

To maximize $\mathcal{L}$ over factorized $q(\mathbf{h}) = \prod_{i=1}^n q_i(h_i)$, hold all $q_{j \ne i}$ fixed and set:

$$
\ln q_i^*(h_i) = \mathbb{E}_{q_{-i}}[\ln p(\mathbf{v}, \mathbf{h})] + \text{const}.
$$

### 3.3 Autoregressive Density Models (NADE / PixelCNN)

Factorize the joint distribution over $\mathbf{x} \in \mathbb{R}^D$ via the probability chain rule with *no* latent variables and *exact* likelihood:

$$
p(\mathbf{x}) = \prod_{d=1}^D p(x_d \mid x_1, \dots, x_{d-1}).
$$

### 3.4 Step-by-Step "Trivial" Details Explained

1. **Why is the ELBO guaranteed to be $\le \ln p(\mathbf{v})$?**
   Because $D_{\text{KL}}(q \Vert p(\cdot \mid \mathbf{v})) \ge 0$ always (by Gibbs' inequality), and $\ln p(\mathbf{v}) = \mathcal{L} + D_{\text{KL}}$. Therefore $\mathcal{L} = \ln p(\mathbf{v}) - D_{\text{KL}} \le \ln p(\mathbf{v})$, with equality if and only if $q(\mathbf{h}) = p(\mathbf{h} \mid \mathbf{v})$.
2. **Why does Mean-Field Variational Inference underestimate posterior variance (mode-seeking)?**
   Maximizing the ELBO minimizes $D_{\text{KL}}(q \Vert p(\cdot \mid \mathbf{v}))$ (reverse KL!). Whenever $p(\mathbf{h} \mid \mathbf{v}) \approx 0$, $q(\mathbf{h})$ pays an infinite penalty $\ln(q/p)$ unless $q(\mathbf{h}) \approx 0$ too. So $q$ locks onto a single mode of a multimodal posterior and ignores the other modes.
3. **What is the key difference between a DBN and a DBM?**
   A **Deep Belief Network (DBN)** is a hybrid model: its top two layers form an *undirected* RBM, while lower layers are *directed* sigmoid belief nets. A **Deep Boltzmann Machine (DBM)** is *entirely undirected*, allowing both bottom-up and top-down feedback during inference.

---

## 4. Algorithms, Failure Modes & Edge Cases

### 4.1 VAE Reparameterization Trick

To backpropagate through stochastic latent samples $\mathbf{z} \sim q_{\mathbf{\phi}}(\mathbf{z} \mid \mathbf{x}) = \mathcal{N}(\mathbf{\mu}(\mathbf{x}), \text{diag}(\mathbf{\sigma}^2(\mathbf{x})))$ where $\mathbf{\mu}, \mathbf{\sigma} \in \mathbb{R}^{B \times k}$:
1. Sample parameter-free noise $\mathbf{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_k)$.
2. Compute $\mathbf{z} = \mathbf{\mu}(\mathbf{x}) + \mathbf{\sigma}(\mathbf{x}) \odot \mathbf{\epsilon}$.
3. Backpropagate gradients directly through $\mathbf{\mu}(\mathbf{x})$ and $\mathbf{\sigma}(\mathbf{x})$ with low variance.

### 4.2 Failure Modes & Edge Cases

- **Posterior Collapse in VAEs:** A powerful autoregressive decoder ignores $\mathbf{z}$ and sets $q_{\mathbf{\phi}}(\mathbf{z} \mid \mathbf{x}) \approx p(\mathbf{z})$ so the KL term drops to $0$. Mitigate with KL warm-up or weaker decoders.
- **Mode Collapse & Training Instability in GANs:** Minimax optimization $\min_G \max_D V(D, G)$ can cause $G$ to map all $\mathbf{z}$ to a single mode that fools $D$, or gradients to vanish when $D$ becomes optimal.
- **Sequential Sampling Bottleneck in Autoregressive Models:** Training is $O(1)$ parallel steps via teacher forcing, but generation requires $D$ sequential passes ($O(D)$).

---

## 5. Lab & Companion Walkthrough

- **Companion Lab ([ch19_20_deep_gen.py](ch19_20_deep_gen.py)):** Executes mean-field coordinate ascent fixed-point updates on a coupled 2-variable binary posterior and computes exact autoregressive chain-rule joint probabilities.
- **Solved Numericals ([02-Solved-Numericals.md](02-Solved-Numericals.md)):** Walks through the fixed-point convergence ($\mu_1 = \mu_2 \approx 0.713$) and 3-bit autoregressive probability calculation step by step.

---

## 6. Summary, Key Takeaways & Navigation

- **ELBO = Log-Likelihood minus Reverse KL:** Maximizing the ELBO simultaneously tightens the variational bound and raises $\ln p(\mathbf{v})$.
- **Mean-field is mode-seeking:** Reverse KL penalizes placing mass where $p(\mathbf{h} \mid \mathbf{v})$ is zero, underestimating posterior uncertainty.
- **Deep generative families trade off likelihood, sample quality, and speed:** VAEs optimize a tractable ELBO, GANs optimize an implicit minimax game for sharp samples, and autoregressive models give exact likelihoods at the cost of $O(D)$ sequential sampling.

← [Previous: Ch 16–18 Graphical Models, MCMC & Partition Functions](../Ch16-18-Structured-Probabilistic-Models-and-Inference/01-Chapter-Notes.md) | [Module Index](../README.md)
