# Chapters 16–18: Exemplar Methods, Trees/GBDT, Kernels, and Gaussian Processes

| Field | Details |
| :--- | :--- |
| **Module** | [README](../README.md) |
| **Book Chapters** | Kevin P. Murphy, *Probabilistic Machine Learning: An Introduction* (Vol. 1, MIT Press, 2022), Part IV (Ch. 16–18) |
| **Prerequisites** | [Ch 1–3: Linear-Gaussian Systems](../Ch01-03-Probability-and-Distributions/01-Chapter-Notes.md), [Ch 7–8: Woodbury & Determinant Lemma](../Ch07-08-LinearAlgebra-and-Optimization/01-Chapter-Notes.md) |
| **Companion Lab** | [ch16_18_kernels_gp_pytorch.py](ch16_18_kernels_gp_pytorch.py) |
| **Quiz & Solutions** | [02-Quiz-and-Solutions.md](02-Quiz-and-Solutions.md) |
| **Key Concepts** | KNN & KDE, Mercer Kernels, Representer Theorem, Gaussian Process Posterior, Log Marginal Likelihood (Type-II MLE), CART, Random Forests, XGBoost / GBDT |

---

## 1. Chapter Overview & Visual Architecture

Part IV shifts from fixed-size parametric models to **nonparametric and kernel methods**, where model capacity grows with the dataset. Chapter 16 introduces exemplar-based models (KNN, KDE). Chapter 17 replaces explicit high-dimensional feature maps with positive-semidefinite Mercer kernels and elevates Ridge Regression into **Gaussian Process Regression**—a closed-form distribution over functions. Chapter 18 covers decision trees, Random Forests (variance reduction via bagging), and Gradient Boosted Decision Trees (functional gradient descent—the dominant baseline for tabular data).

```mermaid
flowchart LR
    Data["Training Data (X, y)"] -->|"Nonparametric Similarity"| KNN["Ch. 16: KNN & KDE"]
    Data -->|"PSD Kernel K(X, X)"| GP["Ch. 17: Gaussian Process Posterior"]
    GP -->|"Log Marginal Likelihood"| Hyper["Type-II MLE: Tune (ell, sigma_f, sigma_y)"]
    Data -->|"Axis-Aligned Splits"| Tree["Ch. 18: CART Decision Trees"]
    Tree -->|"Bagging + Feature Subsampling"| RF["Random Forests (Reduce Variance)"]
    Tree -->|"Functional Gradient Descent"| GBDT["GBDT / XGBoost (Reduce Bias)"]
```

---

## 2. Beginner Intuition ("Why This Exists")

- **Why kernels instead of explicit polynomial features:** Mapping $\mathbf{x} \in \mathbb{R}^D$ to infinite-dimensional features (like an RBF expansion) is impossible explicitly, yet computing inner products $k(\mathbf{x}, \mathbf{x}') = \langle \mathbf{\phi}(\mathbf{x}), \mathbf{\phi}(\mathbf{x}') \rangle$ takes $O(D)$ time. The Representer Theorem proves that the optimal function *only* needs those pairwise inner products.
- **Why GPs for small-to-medium scientific data:** Deep nets need large datasets and give poorly calibrated uncertainty. A Gaussian Process gives exact closed-form epistemic uncertainty that shrinks near observed points and grows in unexplored regions—and tunes its own smoothness via marginal likelihood.
- **Why GBDTs still dominate tabular benchmarks:** Tabular features are heterogeneous, unnormalized, and have sharp axis-aligned thresholds that shallow boosted trees capture with minimal tuning.

---

## 3. Core Mathematics & Derivations

### 3.1 Mercer Kernels & Complete Proof of the Representer Theorem (Ch. 17.1)

A symmetric function $k : \mathcal{X} \times \mathcal{X} \to \mathbb{R}$ is a **Mercer (PSD) kernel** iff for every finite set $\{\mathbf{x}_1, \dots, \mathbf{x}_N\}$, the Gram matrix $K_{ij} = k(\mathbf{x}_i, \mathbf{x}_j)$ ($K \in \mathbb{R}^{N \times N}$) is positive semidefinite ($K \succeq 0$). It induces a Reproducing Kernel Hilbert Space (RKHS) $\mathcal{H}$ with reproducing property $f(\mathbf{x}) = \langle f, k(\mathbf{x}, \cdot)\rangle_{\mathcal{H}}$.

**Theorem (Representer Theorem):** Any minimizer $f^* \in \mathcal{H}$ of the regularized empirical risk:

$$
J(f) = \sum_{i=1}^N L\big(y_i, f(\mathbf{x}_i)\big) + \lambda \Vert f\Vert_{\mathcal{H}}^2 \qquad (\lambda > 0)
$$

has the exact finite representation $f^*(\mathbf{x}) = \sum_{i=1}^N \alpha_i k(\mathbf{x}_i, \mathbf{x})$.

**Proof:** Decompose any $f \in \mathcal{H}$ orthogonally into $f = f_\parallel + f_\perp$, where $f_\parallel \in \text{span}\{k(\mathbf{x}_1, \cdot), \dots, k(\mathbf{x}_N, \cdot)\}$ and $f_\perp \perp \text{span}\{k(\mathbf{x}_i, \cdot)\}_{i=1}^N$.
1. At every training point $\mathbf{x}_i$, by the reproducing property:

$$
f(\mathbf{x}_i) = \langle f_\parallel + f_\perp,\; k(\mathbf{x}_i, \cdot)\rangle_{\mathcal{H}} = f_\parallel(\mathbf{x}_i) + \underbrace{\langle f_\perp, k(\mathbf{x}_i, \cdot)\rangle_{\mathcal{H}}}_{= 0} = f_\parallel(\mathbf{x}_i)
$$

So $f_\perp$ has **zero effect** on the data loss $\sum_i L(y_i, f(\mathbf{x}_i))$.
2. For the regularizer, by Pythagoras in $\mathcal{H}$:

$$
\Vert f\Vert_{\mathcal{H}}^2 = \Vert f_\parallel\Vert_{\mathcal{H}}^2 + \Vert f_\perp\Vert_{\mathcal{H}}^2 \ge \Vert f_\parallel\Vert_{\mathcal{H}}^2
$$

with strict inequality whenever $f_\perp \neq 0$. Thus any minimizer *must* satisfy $f_\perp = 0 \implies f^* = f_\parallel = \sum_{i=1}^N \alpha_i k(\mathbf{x}_i, \cdot)$. $\qquad \blacksquare$

### 3.2 Gaussian Process Regression: Posterior & Log Marginal Likelihood (Ch. 17.2)

A **Gaussian Process** $f(\mathbf{x}) \sim \mathcal{GP}(m(\mathbf{x}), k(\mathbf{x}, \mathbf{x}'))$ is a collection of random variables, any finite subset of which is jointly Gaussian. Given training inputs $X \in \mathbb{R}^{N \times D}$, test inputs $X_* \in \mathbb{R}^{M \times D}$, and noisy targets $\mathbf{y} = \mathbf{f} + \mathbf{\epsilon} \in \mathbb{R}^N$ with $\mathbf{\epsilon} \sim \mathcal{N}(\mathbf{0}, \sigma_y^2 I_N)$, the joint distribution (assuming $m(\mathbf{x}) = 0$) is:

$$
\begin{bmatrix} \mathbf{y} \\ \mathbf{f}_* \end{bmatrix} \sim \mathcal{N}\left(\mathbf{0},\;\; \begin{bmatrix} K(X, X) + \sigma_y^2 I_N & K(X, X_*) \\ K(X_*, X) & K(X_*, X_*) \end{bmatrix}\right)
$$

where $K(X, X) \in \mathbb{R}^{N \times N}$, $K(X_*, X) \in \mathbb{R}^{M \times N}$, and $K(X_*, X_*) \in \mathbb{R}^{M \times M}$. Applying Ch. 3's exact Gaussian conditioning formulas gives the GP posterior $p(\mathbf{f}_* \mid X_*, X, \mathbf{y}) = \mathcal{N}(\mathbf{\mu}_*, \Sigma_*)$:

$$
\mathbf{\mu}_* = K(X_*, X)\big(K(X, X) + \sigma_y^2 I_N\big)^{-1}\mathbf{y} \in \mathbb{R}^M
$$

$$
\Sigma_* = K(X_*, X_*) - K(X_*, X)\big(K(X, X) + \sigma_y^2 I_N\big)^{-1} K(X, X_*) \in \mathbb{R}^{M \times M}
$$

**Hyperparameter Learning via Log Marginal Likelihood (Type-II MLE):**
Let $K_y = K(X, X) + \sigma_y^2 I_N$. Integrating out $\mathbf{f}$ yields $\mathbf{y} \mid X \sim \mathcal{N}(\mathbf{0}, K_y)$:

$$
\log p(\mathbf{y} \mid X, \mathbf{\theta}) = \underbrace{-\frac{1}{2}\mathbf{y}^T K_y^{-1} \mathbf{y}}_{\text{Data fit}} - \underbrace{\frac{1}{2}\log |K_y|}_{\text{Complexity penalty (Occam's Razor)}} - \frac{N}{2}\log(2\pi)
$$

Maximizing this w.r.t. kernel lengthscale $\ell$, signal variance $\sigma_f^2$, and noise $\sigma_y^2$ automatically prevents overfitting without a validation set.

### 3.3 Trees, Random Forests & Gradient Boosted Trees (Ch. 18)

#### CART Splitting Criteria
At node $m$ with $N_m$ samples and class proportions $\hat{p}_{mc}$:
- **Gini Impurity:** $G_m = \sum_{c=1}^C \hat{p}_{mc}(1 - \hat{p}_{mc}) = 1 - \sum_{c=1}^C \hat{p}_{mc}^2$.
- **Cross-Entropy (Deviance):** $H_m = -\sum_{c=1}^C \hat{p}_{mc} \log \hat{p}_{mc}$.
- **Regression (MSE):** Predict node mean $\bar{y}_m$ and minimize $\sum_{i \in m}(y_i - \bar{y}_m)^2$.

#### Bagging (Random Forests) vs. Gradient Boosting (XGBoost / LightGBM)
- **Random Forests:** Train $B$ deep trees on bootstrap samples with random feature subsampling ($m \approx \sqrt{D}$) at each split to **decorrelate** trees. If trees have variance $\sigma^2$ and pairwise correlation $\rho$, ensemble variance is $\rho \sigma^2 + \frac{1-\rho}{B}\sigma^2$.
- **Gradient Boosting (Functional Gradient Descent):** Maintain additive model $F_m(\mathbf{x}) = F_{m-1}(\mathbf{x}) + \eta \, h_m(\mathbf{x})$. At step $m$, compute **pseudo-residuals** $r_{im} = -\left[\frac{\partial L(y_i, F(\mathbf{x}_i))}{\partial F(\mathbf{x}_i)}\right]_{F = F_{m-1}}$ and fit a shallow tree $h_m$ to $(\mathbf{x}_i, r_{im})$. XGBoost uses second-order Taylor expansion to compute optimal leaf weights:

$$
w_j^* = -\frac{\sum_{i \in j} g_i}{\sum_{i \in j} h_i + \lambda}
$$

### 3.4 Worked Numericals

#### Numerical 1: 1-Point GP Posterior & Occam Complexity Term
Let $k(x, x') = \sigma_f^2 \exp\big(-\frac{(x-x')^2}{2\ell^2}\big)$ with $\sigma_f^2 = 4.0$, $\ell = 1.0$, and noise $\sigma_y^2 = 1.0$. We observe $(x_1 = 0, y_1 = 5.0)$. Compute $\mu_*$ and $\sigma_*^2$ at $x_* = 0$, and compute $\log p(y_1 \mid x_1)$.

**Solution:**
1. $K_y = k(0, 0) + \sigma_y^2 = 4.0 + 1.0 = 5.0$.
2. At $x_* = 0$: $k(0, 0) = 4.0$:

$$
\mu_* = 4.0 \cdot \frac{1}{5.0}(5.0) = \mathbf{4.0}, \qquad \sigma_*^2 = 4.0 - \frac{4.0^2}{5.0} = 4.0 - 3.2 = \mathbf{0.8}
$$

3. Log marginal likelihood:

$$
\log p(y_1) = -\frac{1}{2}\frac{5^2}{5} - \frac{1}{2}\ln(5) - \frac{1}{2}\ln(2\pi) = -2.5 - 0.8047 - 0.9189 = \mathbf{-4.2236}
$$

#### Numerical 2: XGBoost Second-Order Optimal Leaf Weight
In a leaf $j$ containing 3 samples, first derivatives (gradients) are $g = [-0.6, -0.4, 0.2]$ and second derivatives (hessians) are $h = [0.25, 0.25, 0.20]$, with $L_2$ leaf penalty $\lambda = 0.30$. Compute the optimal leaf weight $w_j^*$.

**Solution:**

$$
G_j = -0.6 - 0.4 + 0.2 = -0.8, \qquad H_j = 0.25 + 0.25 + 0.20 = 0.70
$$

$$
w_j^* = -\frac{G_j}{H_j + \lambda} = -\frac{-0.8}{0.70 + 0.30} = +\mathbf{0.80}
$$

---

## 4. Algorithms, Failure Modes & Edge Cases

### 4.1 Cholesky-Based Exact GP Inference
1. Form $K_y = K(X, X) + (\sigma_y^2 + \epsilon_{\text{jitter}}) I_N$ and factorize $L = \text{cholesky}(K_y)$ in $O(N^3)$.
2. Solve $\mathbf{\alpha} = L^T \backslash (L \backslash \mathbf{y})$ so $\mathbf{\mu}_* = K(X_*, X) \mathbf{\alpha}$.
3. Solve $V = L \backslash K(X, X_*)$ so $\text{diag}(\Sigma_*) = \text{diag}(K(X_*, X_*)) - \sum_{\text{rows}} V^2$, and $\log |K_y| = 2 \sum_{i=1}^N \log L_{ii}$.

### 4.2 Failure Modes & Edge Cases

- **Pitfall 1 — Curse of Dimensionality in KNN / RBF Kernels:** In $D = 100$ dimensions, volume concentrates in the outer shell and pairwise distances between random points become nearly identical—unless features lie on a low-dimensional manifold or metric learning is used.
- **Pitfall 2 — Exact GP $O(N^3)$ Scaling:** Cholesky factorization of $K_y$ takes $O(N^3)$ time and $O(N^2)$ memory, limiting exact GPs to $N \lesssim 10{,}000$ (motivating Sparse / Inducing-Point GPs in Vol. 2).
- **Pitfall 3 — Overfitting GBDT Without Shrinkage/Depth Limits:** Deep trees ($d > 8$) or learning rate $\eta = 1.0$ memorize noise quickly; use shallow trees ($d \in [3, 6]$), small $\eta \in [0.01, 0.1]$, and early stopping.

---

## 5. Lab & Companion Walkthrough

- **PyTorch Verification Lab ([ch16_18_kernels_gp_pytorch.py](ch16_18_kernels_gp_pytorch.py)):** Verifies PSD properties of RBF Gram matrices, implements exact Cholesky GP regression posterior and log marginal likelihood optimization, and demonstrates hyperparameter tuning.
- **Quiz & Solutions ([02-Quiz-and-Solutions.md](02-Quiz-and-Solutions.md)):** Worked problems on the Representer Theorem, GP conditioning, Occam's razor complexity term, and Random Forest / XGBoost variance & leaf weights.

---

## 6. Summary, Key Takeaways & Navigation

- **Representer Theorem:** Any $L_2$-regularized RKHS solution lies in the finite span of training kernels $\sum_{i=1}^N \alpha_i k(\mathbf{x}_i, \mathbf{x})$.
- **Gaussian Processes:** Exact posterior mean and covariance follow from Ch. 3's Gaussian conditioning, while log marginal likelihood balances data fit against $\frac{1}{2}\log |K_y|$.
- **Tree Ensembles:** Random Forests reduce variance by decorrelating deep trees; GBDT/XGBoost reduce bias via functional Newton steps.

**Checklist:**
- [ ] Prove the Representer Theorem via $f = f_\parallel + f_\perp$.
- [ ] Derive GP posterior mean, variance, and log marginal likelihood.
- [ ] Run [ch16_18_kernels_gp_pytorch.py](ch16_18_kernels_gp_pytorch.py) to verify GP regression and RBF PSD Gram matrices.

---

← [Previous: Ch 12–15 Deep Neural Networks](../Ch12-15-Deep-Neural-Networks/01-Chapter-Notes.md) | [Module Index](../README.md) | [Next: Ch 19–21 Learning Theory, PCA & EM](../Ch19-21-LearningTheory-PCA-and-EM/01-Chapter-Notes.md) →
