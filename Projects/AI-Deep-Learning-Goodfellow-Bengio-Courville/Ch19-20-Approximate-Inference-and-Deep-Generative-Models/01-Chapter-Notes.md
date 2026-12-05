# Chapters 19–20: Approximate Inference & Deep Generative Models

## 1. Beginner Intuition
- **Approximate Inference (Ch 19):** Even with a trained probabilistic model, computing the posterior $p(\mathbf{h} \mid \mathbf{v})$ is usually intractable. **Variational Inference** turns inference into optimization: pick a tractable family $q(\mathbf{h})$ (e.g. factorized **mean-field** $q(\mathbf{h}) = \prod_i q(h_i)$) and maximize the **ELBO** $\mathcal{L}(\mathbf{v}, \boldsymbol{\theta}, q)$.
- **Deep Generative Models (Ch 20):** Combine deep neural networks with probabilistic modeling — **Deep Belief Networks (DBNs)**, **Deep Boltzmann Machines (DBMs)**, **VAEs**, **GANs**, and **Autoregressive Networks (NADE / PixelRNN)**.

## 2. Core Mathematics

### 2.1 EM & Variational Free Energy (ELBO)
$$\ln p(\mathbf{v}; \boldsymbol{\theta}) = \mathcal{L}(\mathbf{v}, \boldsymbol{\theta}, q) + D_{\text{KL}}\big(q(\mathbf{h}) \,\|\, p(\mathbf{h} \mid \mathbf{v}; \boldsymbol{\theta})\big),$$
where $\mathcal{L}(\mathbf{v}, \boldsymbol{\theta}, q) = \mathbb{E}_{\mathbf{h} \sim q}[\ln p(\mathbf{v}, \mathbf{h}; \boldsymbol{\theta})] + H(q)$.
- **EM Algorithm:**
  - **E-step:** Maximize $\mathcal{L}$ w.r.t. $q$ (setting $q(\mathbf{h}) = p(\mathbf{h} \mid \mathbf{v}; \boldsymbol{\theta})$ when exact, or mean-field updates otherwise).
  - **M-step:** Maximize $\mathcal{L}$ w.r.t. $\boldsymbol{\theta}$ for fixed $q$.

### 2.2 Mean-Field Coordinate Ascent
To maximize $\mathcal{L}$ over factorized $q(\mathbf{h}) = \prod_{i=1}^n q_i(h_i)$, hold all $q_{j \ne i}$ fixed and set:
$$\ln q_i^*(h_i) = \mathbb{E}_{q_{-i}}[\ln p(\mathbf{v}, \mathbf{h})] + \text{const}.$$

### 2.3 Autoregressive Density Models (NADE / PixelCNN)
Factorize the joint distribution via the probability chain rule with *no* latent variables and *exact* likelihood:
$$p(\mathbf{x}) = \prod_{d=1}^D p(x_d \mid x_1, \dots, x_{d-1}).$$

---

## 3. Step-by-Step "Trivial" Details Explained
1. **Why is the ELBO guaranteed to be $\le \ln p(\mathbf{v})$?**
   Because $D_{\text{KL}}(q \| p(\cdot \mid \mathbf{v})) \ge 0$ always (by Gibbs' inequality), and $\ln p(\mathbf{v}) = \mathcal{L} + D_{\text{KL}}$. Therefore $\mathcal{L} = \ln p(\mathbf{v}) - D_{\text{KL}} \le \ln p(\mathbf{v})$, with equality if and only if $q(\mathbf{h}) = p(\mathbf{h} \mid \mathbf{v})$.
2. **Why does Mean-Field Variational Inference underestimate posterior variance (mode-seeking)?**
   Maximizing the ELBO minimizes $D_{\text{KL}}(q \| p(\cdot \mid \mathbf{v}))$ (reverse KL!). Whenever $p(\mathbf{h} \mid \mathbf{v}) \approx 0$, $q(\mathbf{h})$ pays an infinite penalty $\ln(q/p)$ unless $q(\mathbf{h}) \approx 0$ too. So $q$ locks onto a single mode of a multimodal posterior and ignores the other modes.
3. **What is the key difference between a DBN and a DBM?**
   A **Deep Belief Network (DBN)** is a hybrid model: its top two layers form an *undirected* RBM, while lower layers are *directed* sigmoid belief nets. A **Deep Boltzmann Machine (DBM)** is *entirely undirected*, allowing both bottom-up and top-down feedback during inference.
