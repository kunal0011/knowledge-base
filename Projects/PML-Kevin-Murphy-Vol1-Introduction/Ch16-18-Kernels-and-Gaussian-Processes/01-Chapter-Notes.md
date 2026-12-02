# Chapters 16–18: Exemplar Methods, Trees/Ensembles, Kernels, and Gaussian Processes

> **Book:** Kevin P. Murphy, *Probabilistic Machine Learning: An Introduction* (Vol. 1), Part IV (Ch. 16–18)  
> **Companion Lab:** [ch16_18_kernels_gp_pytorch.py](ch16_18_kernels_gp_pytorch.py)

---

## 1. Key Intuition (Ch. 16–18)

Parametric models compress training data into a fixed vector $\mathbf{w}$. **Nonparametric & Kernel models** keep the training data (or a growing representation) at test time:
- **KNN / Trees / GBDT (Ch. 16 & 18):** Partition input space via Voronoi cells or axis-aligned splits; **Gradient Boosted Trees** perform functional gradient descent in function space!
- **Kernels & Representer Theorem (Ch. 17.1–17.3):** Even in an **infinite-dimensional** RKHS feature space $\boldsymbol{\phi}(\mathbf{x})$, the optimal regularized predictor is just a finite linear combination of kernel evaluations $\sum_{i=1}^N \alpha_i k(\mathbf{x}_i, \mathbf{x})$!
- **Gaussian Processes (GPs, Ch. 17.2):** Instead of placing a Gaussian prior on weights $\mathbf{w}$, place a **Gaussian prior directly over functions** $f(\mathbf{x}) \sim \mathcal{GP}(m(\mathbf{x}), k(\mathbf{x}, \mathbf{x}'))$ and condition on data in closed form!

---

## 2. Rigorous Mathematical Formulations & Derivations

### 2.1 Mercer Kernels & Representer Theorem (Ch. 17.1)
A symmetric function $k : \mathcal{X} \times \mathcal{X} \to \mathbb{R}$ is a valid **Mercer (PSD) Kernel** iff for every finite set $\{\mathbf{x}_1, \dots, \mathbf{x}_N\}$, the Gram matrix $K_{ij} = k(\mathbf{x}_i, \mathbf{x}_j)$ is Positive Semidefinite ($K \succeq 0$). By Mercer's theorem, $k(\mathbf{x}, \mathbf{x}') = \langle \boldsymbol{\phi}(\mathbf{x}), \boldsymbol{\phi}(\mathbf{x}') \rangle_{\mathcal{H}}$.
- **RBF (Squared Exponential) Kernel:** $k(\mathbf{x}, \mathbf{x}') = \sigma_f^2 \exp\left(-\frac{\|\mathbf{x} - \mathbf{x}'\|_2^2}{2\ell^2}\right)$ (corresponds to an *infinite-dimensional* $\boldsymbol{\phi}(\mathbf{x})$!).
- **Representer Theorem:** Any minimizer of $\sum_{i=1}^N L(y_i, f(\mathbf{x}_i)) + \lambda \|f\|_{\mathcal{H}}^2$ over RKHS $\mathcal{H}$ has the exact form $f^*(\mathbf{x}) = \sum_{i=1}^N \alpha_i k(\mathbf{x}_i, \mathbf{x})$. *(Proof: decompose $f = f_\parallel + f_\perp$ where $f_\perp \perp \text{span}\{k(\mathbf{x}_i, \cdot)\}$; $f_\perp(\mathbf{x}_i) = \langle f_\perp, k(\mathbf{x}_i, \cdot)\rangle = 0$ leaves the data loss unchanged while $\|f_\parallel + f_\perp\|_{\mathcal{H}}^2 = \|f_\parallel\|_{\mathcal{H}}^2 + \|f_\perp\|_{\mathcal{H}}^2$ strictly penalizes $f_\perp \neq 0$!)*

### 2.2 Exact Gaussian Process Regression Posterior & Marginal Likelihood (Ch. 17.2)
Given noisy observations $\mathbf{y} = \mathbf{f} + \boldsymbol{\epsilon}$ with $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \sigma_y^2 I_N)$, the joint distribution of training outputs $\mathbf{y}$ and test function values $\mathbf{f}_*$ at $X_*$ is:
$$\begin{bmatrix} \mathbf{y} \\ \mathbf{f}_* \end{bmatrix} \sim \mathcal{N}\left(\mathbf{0},\; \begin{bmatrix} K(X, X) + \sigma_y^2 I_N & K(X, X_*) \\ K(X_*, X) & K(X_*, X_*) \end{bmatrix}\right)$$
Applying Week 09's exact Gaussian conditioning formulas ($\boldsymbol{\mu}_{1\mid 2}$ and $\Sigma_{1\mid 2}$) gives the GP posterior:
$$\boldsymbol{\mu}_* = K(X_*, X)\big(K(X, X) + \sigma_y^2 I_N\big)^{-1} \mathbf{y}$$
$$\Sigma_* = K(X_*, X_*) - K(X_*, X)\big(K(X, X) + \sigma_y^2 I_N\big)^{-1} K(X, X_*)$$
And the **Log Marginal Likelihood** (used to learn kernel hyperparameters $\ell, \sigma_f, \sigma_y$ without cross-validation!) is:
$$\log p(\mathbf{y} \mid X) = \underbrace{-\frac{1}{2}\mathbf{y}^T K_y^{-1} \mathbf{y}}_{\text{data fit}} - \underbrace{\frac{1}{2}\log |K_y|}_{\text{complexity penalty (Occam's razor!)}} - \frac{N}{2}\log(2\pi), \qquad K_y = K(X, X) + \sigma_y^2 I_N$$

---

## 3. Worked Numericals

### Numerical 1: 1-Point GP Posterior
Let $m(x) = 0$, RBF kernel $k(x, x') = \exp(-(x - x')^2 / 2)$, noise $\sigma_y^2 = 0.25$. We observe 1 point $(x_1 = 0, y_1 = 2.5)$. Predict mean and variance of $f_*$ at $x_* = 0$ and $x_* = 10$.

**Solution:**
Here $K_y = k(0, 0) + \sigma_y^2 = 1 + 0.25 = 1.25$.
- At $x_* = 0$: $k(0, 0) = 1.0$.
  $$\mu_* = 1.0 \cdot \frac{1}{1.25}(2.5) = 2.0, \qquad \sigma_*^2 = 1.0 - 1.0 \cdot \frac{1}{1.25} \cdot 1.0 = 0.20$$
- At $x_* = 10$: $k(10, 0) = e^{-50} \approx 0$.
  $$\mu_* \approx 0 \text{ (reverts to prior mean)}, \qquad \sigma_*^2 \approx 1.0 - 0 = 1.0 \text{ (reverts to prior variance!)}$$

---

## 4. Checklist
- [ ] Prove the Representer Theorem via $f = f_\parallel + f_\perp$.
- [ ] Derive GP posterior mean, variance, and log marginal likelihood.
- [ ] Run [ch16_18_kernels_gp_pytorch.py](ch16_18_kernels_gp_pytorch.py) to verify GP regression and RBF Gram PSD property.
