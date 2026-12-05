# Chapters 19–21: Learning Theory, Probabilistic PCA, Mixture Models, and the EM Algorithm

| Field | Details |
| :--- | :--- |
| **Module** | [README](../README.md) |
| **Book Chapters** | Kevin P. Murphy, *Probabilistic Machine Learning: An Introduction* (Vol. 1, MIT Press, 2022), Part V (Ch. 19–21) |
| **Prerequisites** | [Ch 1–3: Linear-Gaussian Systems](../Ch01-03-Probability-and-Distributions/01-Chapter-Notes.md), [Ch 4–6: KL Divergence](../Ch04-06-Statistics-Decision-InfoTheory/01-Chapter-Notes.md) |
| **Companion Lab** | [ch19_21_theory_pca_em_pytorch.py](ch19_21_theory_pca_em_pytorch.py) |
| **Quiz & Solutions** | [02-Quiz-and-Solutions.md](02-Quiz-and-Solutions.md) |
| **Key Concepts** | PAC Learning, VC Dimension, Double Descent, Probabilistic PCA (PPCA), Factor Analysis, GMMs, ELBO, Expectation-Maximization (EM) |

---

## 1. Chapter Overview & Visual Architecture

Part V moves beyond supervised labels to **generalization theory** and **unsupervised latent-variable models**. Chapter 19 formalizes when low training error guarantees low test error (PAC/VC bounds, Rademacher complexity, and modern Double Descent). Chapter 20 upgrades classical PCA into Probabilistic PCA (PPCA) and Factor Analysis, while Chapter 21 derives the Expectation-Maximization (EM) algorithm via the Evidence Lower Bound (ELBO) to train Gaussian Mixture Models with guaranteed monotonic log-likelihood improvement.

```mermaid
flowchart LR
    E["E-Step: Set q_i(z) = p(z given x_i, theta_t) -> KL = 0, ELBO touches log p(D given theta_t)"] --> M["M-Step: Maximize ELBO w.r.t. theta -> theta_{t+1}"]
    M -->|"log p >= ELBO >= old log p"| E
    PPCA["Ch. 20: PPCA z -> x = Wz + mu + eps"] -.->|"Closed-Form Posterior E[z given x]"| E
```

---

## 2. Beginner Intuition ("Why This Exists")

- **Why Generalization Bounds & Double Descent matter:** Classical theory warns that adding parameters beyond $N$ causes overfitting, yet modern neural networks generalize with $P \gg N$. Understanding both the classical VC regime and the overparameterized minimum-norm interpolation regime explains why.
- **Why Probabilistic PCA beats standard SVD PCA:** Standard PCA is a geometric projection with no probability density $p(\mathbf{x})$ and no principled way to handle missing values. PPCA defines a generative model $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, I_K) \to \mathbf{x} \sim \mathcal{N}(W\mathbf{z} + \mathbf{\mu}, \sigma^2 I_D)$, enabling anomaly detection, likelihood scoring, and EM with missing entries.
- **Why EM is needed for Mixture Models:** In a GMM, $\log \sum_{k=1}^K \pi_k \mathcal{N}(\mathbf{x}_i \mid \mathbf{\mu}_k, \Sigma_k)$ traps a sum inside the logarithm, coupling all cluster parameters. EM introduces soft responsibilities $r_{ik}$ to decouple the $K$ clusters into closed-form weighted updates at each iteration.

---

## 3. Core Mathematics & Derivations

### 3.1 Learning Theory & Generalization Bounds (Ch. 19)

- **Finite Hypothesis Class $|\mathcal{H}|$ (Hoeffding + Union Bound):** With probability $\ge 1 - \delta$, every $h \in \mathcal{H}$ satisfies:

$$
R(h) \le \hat{R}_N(h) + \sqrt{\frac{\ln|\mathcal{H}| + \ln(2/\delta)}{2N}}
$$

- **Infinite Hypothesis Class (VC Dimension $d_{\text{VC}}$):** Maximum number of points $\mathcal{H}$ can shatter (assign all $2^{d_{\text{VC}}}$ binary labelings). For linear hyperplanes in $\mathbb{R}^D$, $d_{\text{VC}} = D + 1$.
- **Double Descent (Ch. 19.5):** Beyond the interpolation threshold ($P \approx N$), overparameterized models trained with SGD find smooth minimum-norm solutions whose test error drops again.

### 3.2 Probabilistic PCA & Factor Analysis (Ch. 20)

#### Generative Model & Marginal Distribution of PPCA (Tipping & Bishop, 1999)
Let latent code $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, I_K)$ ($K < D$) and $\mathbf{x} \mid \mathbf{z} \sim \mathcal{N}(W\mathbf{z} + \mathbf{\mu}, \sigma^2 I_D)$ with factor loading matrix $W \in \mathbb{R}^{D \times K}$ and mean $\mathbf{\mu} \in \mathbb{R}^D$.
Using Ch. 3's Linear-Gaussian marginal formula:

$$
p(\mathbf{x}) = \mathcal{N}\big(\mathbf{\mu},\;\; W W^T + \sigma^2 I_D\big)
$$

And the exact latent posterior $p(\mathbf{z} \mid \mathbf{x}) = \mathcal{N}(\mathbf{m}, M^{-1}\sigma^2)$ ($M \in \mathbb{R}^{K \times K}$) is:

$$
M = W^T W + \sigma^2 I_K, \qquad \mathbb{E}[\mathbf{z} \mid \mathbf{x}] = M^{-1} W^T (\mathbf{x} - \mathbf{\mu})
$$

- **Why PPCA Beats Standard PCA:** (1) Defines a proper density $p(\mathbf{x})$ for anomaly detection & likelihood scoring; (2) uses only $O(DK)$ parameters instead of $O(D^2)$ full covariance; (3) as $\sigma^2 \to 0$, $\mathbb{E}[\mathbf{z} \mid \mathbf{x}] \to (W^T W)^{-1} W^T (\mathbf{x} - \mathbf{\mu})$, recovering **exact orthogonal PCA projection**.
- **Factor Analysis (FA):** Replaces isotropic noise $\sigma^2 I_D$ with diagonal $\Psi = \text{diag}(\psi_1, \dots, \psi_D)$, making FA invariant to feature scaling.

### 3.3 Mixture Models & Complete Derivation of EM (Ch. 21)

#### Why Direct MLE Fails for GMMs
For a $K$-component Gaussian Mixture Model, $p(\mathbf{x}_i \mid \theta) = \sum_{k=1}^K \pi_k \mathcal{N}(\mathbf{x}_i \mid \mathbf{\mu}_k, \Sigma_k)$. Taking the log produces $\sum_{i=1}^N \ln\big(\sum_{k=1}^K \pi_k \mathcal{N}(\dots)\big)$—the **sum inside the log** prevents closed-form decoupling.

#### Complete Proof of EM Monotonicity via the ELBO (Ch. 21.3)
For *any* variational distribution $q_i(\mathbf{z}_i)$ over latent $\mathbf{z}_i$:

$$
\log p(\mathbf{x}_i \mid \theta) = \mathbb{E}_{q_i}\left[\log \frac{p(\mathbf{x}_i, \mathbf{z}_i \mid \theta)}{q_i(\mathbf{z}_i)} \cdot \frac{q_i(\mathbf{z}_i)}{p(\mathbf{z}_i \mid \mathbf{x}_i, \theta)}\right] = \underbrace{\mathbb{E}_{q_i}\left[\log \frac{p(\mathbf{x}_i, \mathbf{z}_i \mid \theta)}{q_i(\mathbf{z}_i)}\right]}_{\mathcal{L}(q_i, \theta)\text{ (ELBO)}} + \underbrace{D_{\text{KL}}\big(q_i(\mathbf{z}_i) \Vert p(\mathbf{z}_i \mid \mathbf{x}_i, \theta)\big)}_{\ge 0}
$$

1. **E-step:** Fix $\theta^{(t)}$ and set $q_i^{(t)}(\mathbf{z}_i) = p(\mathbf{z}_i \mid \mathbf{x}_i, \theta^{(t)})$. Then $D_{\text{KL}} = 0$, so $\sum_i \mathcal{L}(q_i^{(t)}, \theta^{(t)}) = \log p(\mathcal{D} \mid \theta^{(t)})$.
2. **M-step:** Fix $q_i^{(t)}$ and maximize the expected complete-data log-likelihood $Q(\theta, \theta^{(t)}) = \sum_i \mathbb{E}_{q_i^{(t)}}[\log p(\mathbf{x}_i, \mathbf{z}_i \mid \theta)]$ (dropping the entropy $-\mathbb{E}_{q_i^{(t)}}[\log q_i^{(t)}]$ which is constant in $\theta$).
3. **Monotonicity:**

$$
\log p(\mathcal{D} \mid \theta^{(t+1)}) \ge \sum_{i=1}^N \mathcal{L}(q_i^{(t)}, \theta^{(t+1)}) \ge \sum_{i=1}^N \mathcal{L}(q_i^{(t)}, \theta^{(t)}) = \log p(\mathcal{D} \mid \theta^{(t)})
$$

#### Exact GMM E-Step and M-Step Equations
- **E-Step (Soft Responsibilities, $R \in \mathbb{R}^{N \times K}$):**

$$
r_{ik} = p(z_i = k \mid \mathbf{x}_i, \theta^{(t)}) = \frac{\pi_k \mathcal{N}(\mathbf{x}_i \mid \mathbf{\mu}_k, \Sigma_k)}{\sum_{j=1}^K \pi_j \mathcal{N}(\mathbf{x}_i \mid \mathbf{\mu}_j, \Sigma_j)}
$$

- **M-Step:** Let $N_k = \sum_{i=1}^N r_{ik}$ be the effective cluster count:

$$
\pi_k^{\text{new}} = \frac{N_k}{N}, \qquad \mathbf{\mu}_k^{\text{new}} = \frac{1}{N_k}\sum_{i=1}^N r_{ik} \mathbf{x}_i, \qquad \Sigma_k^{\text{new}} = \frac{1}{N_k}\sum_{i=1}^N r_{ik}(\mathbf{x}_i - \mathbf{\mu}_k^{\text{new}})(\mathbf{x}_i - \mathbf{\mu}_k^{\text{new}})^T
$$

### 3.4 Worked Numericals

#### Numerical 1: PPCA Covariance Matrix
In a 2D-to-1D PPCA model, $W = [2, 0]^T$ and $\sigma^2 = 1.0$. Compute the marginal covariance $\Sigma = W W^T + \sigma^2 I_2$ and its eigenvalues.

**Solution:**

$$
W W^T + \sigma^2 I_2 = \begin{bmatrix} 4 & 0 \\ 0 & 0 \end{bmatrix} + \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix} = \begin{bmatrix} 5 & 0 \\ 0 & 1 \end{bmatrix}
$$

Eigenvalues are $\lambda_1 = 5$ (signal + noise) and $\lambda_2 = 1$ (pure isotropic noise $\sigma^2$).

#### Numerical 2: GMM M-Step Update
Four points $x = [1, 2, 5, 6]$ have E-step responsibilities for cluster 1 equal to $r_{:, 1} = [0.9, 0.8, 0.2, 0.1]$. Compute $\pi_1^{\text{new}}$ and $\mu_1^{\text{new}}$.

**Solution:**
- $N_1 = 0.9 + 0.8 + 0.2 + 0.1 = 2.0$.
- $\pi_1^{\text{new}} = \frac{2.0}{4} = \mathbf{0.50}$.
- $\mu_1^{\text{new}} = \frac{0.9(1) + 0.8(2) + 0.2(5) + 0.1(6)}{2.0} = \frac{0.9 + 1.6 + 1.0 + 0.6}{2.0} = \frac{4.1}{2.0} = \mathbf{2.05}$.

---

## 4. Algorithms, Failure Modes & Edge Cases

### 4.1 Numerically Stable GMM-EM Loop
1. Initialize $(\pi_k, \mathbf{\mu}_k, \Sigma_k)$ via K-Means++ to avoid poor local optima.
2. **E-step in log-space:** Compute $\log \tilde{r}_{ik} = \log \pi_k + \log \mathcal{N}(\mathbf{x}_i \mid \mathbf{\mu}_k, \Sigma_k)$, then normalize via log-sum-exp across $k$ to get $r_{ik} = \exp(\log \tilde{r}_{ik} - \text{lse}_i)$.
3. **M-step with covariance floor:** Update $\pi_k, \mathbf{\mu}_k, \Sigma_k$, adding $\epsilon I_D$ to $\Sigma_k$ before Cholesky decomposition.

### 4.2 Failure Modes & Edge Cases

- **Pitfall 1 — GMM Singularity Collapse:** Unregularized GMM MLE can collapse a component onto a single data point $\mathbf{\mu}_k = \mathbf{x}_i$ with $\Sigma_k \to 0$, sending likelihood $\to +\infty$. Always enforce a `min_var` floor $\epsilon I_D$ or a MAP Wishart covariance prior.
- **Pitfall 2 — Local Optima & Label Switching:** EM only guarantees convergence to a stationary point (not the global optimum), and cluster indices are non-identifiable up to permutation. Run multiple restarts and pick the highest log-likelihood.
- **Pitfall 3 — Rotationally Non-Identifiable PPCA Loadings:** $W R$ for any orthogonal $R \in O(K)$ produces the exact same marginal covariance $W R R^T W^T + \sigma^2 I_D = W W^T + \sigma^2 I_D$.

---

## 5. Lab & Companion Walkthrough

- **PyTorch Verification Lab ([ch19_21_theory_pca_em_pytorch.py](ch19_21_theory_pca_em_pytorch.py)):** Verifies PPCA marginal covariance and posterior projection convergence as $\sigma^2 \to 0$, implements log-space GMM-EM from scratch, and asserts monotonic log-likelihood increase at every step.
- **Quiz & Solutions ([02-Quiz-and-Solutions.md](02-Quiz-and-Solutions.md)):** Practice problems on Hoeffding/VC bounds, PPCA vs. FA scaling invariance, ELBO decomposition, and GMM E/M-step calculations.

---

## 6. Summary, Key Takeaways & Navigation

- **Generalization:** Classical PAC/VC bounds scale with $\sqrt{d_{\text{VC}} / N}$, while Double Descent shows implicit minimum-norm regularization in overparameterized regimes.
- **PPCA:** Turns PCA into a generative density $p(\mathbf{x}) = \mathcal{N}(\mathbf{\mu}, W W^T + \sigma^2 I_D)$ with closed-form latent posterior.
- **EM via ELBO:** Alternating E-steps (setting $q = p(z \mid x, \theta_t)$ so $\text{KL} = 0$) and M-steps (maximizing the ELBO) guarantees $\log p(\mathcal{D} \mid \theta^{(t+1)}) \ge \log p(\mathcal{D} \mid \theta^{(t)})$.

**Checklist:**
- [ ] Prove EM monotonic log-likelihood improvement.
- [ ] Derive PPCA marginal $WW^T + \sigma^2 I$.
- [ ] Run [ch19_21_theory_pca_em_pytorch.py](ch19_21_theory_pca_em_pytorch.py) to verify PPCA and monotonic GMM-EM.

---

← [Previous: Ch 16–18 Kernels & Gaussian Processes](../Ch16-18-Kernels-and-Gaussian-Processes/01-Chapter-Notes.md) | [Module Index](../README.md) | [Next: Ch 22–23 Recommenders & PGMs](../Ch22-23-Recommenders-and-Graphical-Models/01-Chapter-Notes.md) →
