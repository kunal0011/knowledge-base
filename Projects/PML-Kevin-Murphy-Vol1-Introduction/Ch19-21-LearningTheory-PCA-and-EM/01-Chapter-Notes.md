# Chapters 19–21: Learning Theory, Probabilistic PCA, and Mixture Models (EM Algorithm)

> **Book:** Kevin P. Murphy, *Probabilistic Machine Learning: An Introduction* (Vol. 1), Part V (Ch. 19–21)  
> **Companion Lab:** [ch19_21_theory_pca_em_pytorch.py](ch19_21_theory_pca_em_pytorch.py)

---

## 1. Key Intuition (Ch. 19–21)

- **Learning Theory (Ch. 19):** How do we bound generalization error $R(h) - \hat{R}(h)$? Classical bounds use **VC Dimension** or **Rademacher Complexity**, while modern deep learning reveals **Double Descent** (interpolation threshold where test error drops again as parameters $P \gg N$).
- **Probabilistic PCA (Ch. 20):** Upgrades deterministic PCA into a generative latent-variable model $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, I_K)$, $\mathbf{x} \mid \mathbf{z} \sim \mathcal{N}(W\mathbf{z} + \boldsymbol{\mu}, \sigma^2 I_D)$!
- **Gaussian Mixture Models & EM (Ch. 21):** When data comes from $K$ overlapping clusters and cluster labels $z_i \in \{1, \dots, K\}$ are **missing (latent)**, we cannot maximize $\sum_i \log \sum_k \pi_k \mathcal{N}(\mathbf{x}_i \mid \boldsymbol{\mu}_k, \Sigma_k)$ in closed form because of the **sum inside the log**! **Expectation-Maximization (EM)** alternates:
  - **E-step:** Compute soft responsibilities $r_{ik} = p(z_i = k \mid \mathbf{x}_i, \theta^{(t)})$.
  - **M-step:** Update $(\pi_k, \boldsymbol{\mu}_k, \Sigma_k)$ using closed-form weighted MLE!

---

## 2. Rigorous Mathematical Formulations & Derivations

### 2.1 Generalization Bounds: VC Dimension & Rademacher Complexity (Ch. 19)
For binary classification with VC dimension $d_{\text{VC}}$, with probability $\ge 1 - \delta$:
$$R(h) \le \hat{R}_N(h) + O\left(\sqrt{\frac{d_{\text{VC}}\log(N/d_{\text{VC}}) + \log(1/\delta)}{N}}\right)$$
For linear classifiers in $\mathbb{R}^d$ (with bias), $d_{\text{VC}} = d + 1$.

### 2.2 Complete Derivation of EM Monotonicity via ELBO (Ch. 21.3)
For any distribution $q(\mathbf{z}_i)$ over latent variables $\mathbf{z}_i$, the log-likelihood satisfies:
$$\log p(\mathbf{x}_i \mid \theta) = \underbrace{\sum_{\mathbf{z}_i} q(\mathbf{z}_i) \log \frac{p(\mathbf{x}_i, \mathbf{z}_i \mid \theta)}{q(\mathbf{z}_i)}}_{\mathcal{L}(q, \theta)\text{ (ELBO)}} + \underbrace{D_{\text{KL}}\big(q(\mathbf{z}_i) \,\|\, p(\mathbf{z}_i \mid \mathbf{x}_i, \theta)\big)}_{\ge 0}$$
- **E-step (Fixed $\theta^{(t)}$, maximize $\mathcal{L}(q, \theta^{(t)})$ w.r.t. $q$):**
  Since $\log p(\mathbf{x}_i \mid \theta^{(t)})$ is constant in $q$, maximizing the ELBO is equivalent to minimizing $D_{\text{KL}}(q \| p(\mathbf{z}_i \mid \mathbf{x}_i, \theta^{(t)}))$ to **zero** by setting:
  $$q^{(t)}(\mathbf{z}_i) = p(\mathbf{z}_i \mid \mathbf{x}_i, \theta^{(t)})$$
  At this point, the ELBO touches $\log p(\mathbf{x}_i \mid \theta^{(t)})$ **tightly** ($\mathcal{L}(q^{(t)}, \theta^{(t)}) = \log p(\mathbf{x}_i \mid \theta^{(t)})$)!
- **M-step (Fixed $q^{(t)}$, maximize $\mathcal{L}(q^{(t)}, \theta)$ w.r.t. $\theta$):**
  $$\theta^{(t+1)} = \arg\max_\theta \sum_{i=1}^N \mathbb{E}_{q^{(t)}(\mathbf{z}_i)}\big[\log p(\mathbf{x}_i, \mathbf{z}_i \mid \theta)\big]$$
  Because $\mathcal{L}(q^{(t)}, \theta^{(t+1)}) \ge \mathcal{L}(q^{(t)}, \theta^{(t)})$ and $\log p(\mathbf{x}_i \mid \theta^{(t+1)}) \ge \mathcal{L}(q^{(t)}, \theta^{(t+1)})$:
  $$\log p(\mathcal{D} \mid \theta^{(t+1)}) \ge \log p(\mathcal{D} \mid \theta^{(t)})$$
  **Every single EM iteration is guaranteed not to decrease the log-likelihood!**

### 2.3 GMM E-Step and M-Step Equations
- **E-step:** $r_{ik} = \frac{\pi_k \mathcal{N}(\mathbf{x}_i \mid \boldsymbol{\mu}_k, \Sigma_k)}{\sum_{j=1}^K \pi_j \mathcal{N}(\mathbf{x}_i \mid \boldsymbol{\mu}_j, \Sigma_j)}$
- **M-step:** Let $N_k = \sum_{i=1}^N r_{ik}$:
  $$\pi_k = \frac{N_k}{N}, \qquad \boldsymbol{\mu}_k = \frac{1}{N_k}\sum_{i=1}^N r_{ik} \mathbf{x}_i, \qquad \Sigma_k = \frac{1}{N_k}\sum_{i=1}^N r_{ik}(\mathbf{x}_i - \boldsymbol{\mu}_k)(\mathbf{x}_i - \boldsymbol{\mu}_k)^T$$

---

## 3. Worked Numericals

### Numerical 1: 1D GMM E-Step Responsibility
Two 1D clusters have $\pi_1 = \pi_2 = 0.5$, $\mu_1 = 0, \mu_2 = 2$, and shared variance $\sigma^2 = 1$. Compute the responsibility $r_{i1}$ for point $x_i = 1$.

**Solution:**
At $x_i = 1$: $|1 - 0| = 1$ and $|1 - 2| = 1$, so $\mathcal{N}(1 \mid 0, 1) = \mathcal{N}(1 \mid 2, 1)$. With equal priors $\pi_1 = \pi_2 = 0.5$, $r_{i1} = \mathbf{0.50}$ and $r_{i2} = 0.50$.

---

## 4. Checklist
- [ ] Prove EM monotonic likelihood improvement $\ell(\theta^{(t+1)}) \ge \ell(\theta^{(t)})$ via the ELBO.
- [ ] Explain how K-Means is the $\sigma^2 \to 0$ ("hard assignment") limit of GMM-EM.
- [ ] Run [ch19_21_theory_pca_em_pytorch.py](ch19_21_theory_pca_em_pytorch.py) to verify monotonic log-likelihood in GMM-EM.
