# Chapters 7–8: Linear Algebra Identities and First/Second-Order Optimization

> **Book:** Kevin P. Murphy, *Probabilistic Machine Learning: An Introduction* (Vol. 1, MIT Press, 2022), Part II (Ch. 7–8)  
> **Companion Lab:** [ch07_08_opt_pytorch.py](ch07_08_opt_pytorch.py)

---

## 1. Intuition & Engineering Motivation (Chapters 7–8)

Why does Murphy dedicate Part II to **Matrix Identities** and **Continuous Optimization** right before Linear Models & Deep Learning?
- **Linear Algebra (Ch. 7):** In Bayesian inference, Gaussian Processes, and Second-Order Optimizers, we constantly invert and compute determinants of matrices of the form $(A + U C V)$. Direct inversion costs $O(D^3)$—when $D = 50{,}000$, $D^3 \approx 10^{14}$ ops is impossible! The **Woodbury Matrix Identity** and **Matrix Determinant Lemma** flip an $O(D^3)$ bottleneck into $O(K^3)$ (where $K = N \ll D$)!
- **Optimization (Ch. 8):** Every ML model minimizes an objective $\mathcal{L}(\boldsymbol{\theta})$. Understanding **Convexity**, **Gradient Descent**, **Newton / Quasi-Newton (L-BFGS)**, **Momentum / Adam**, and **Proximal Gradient (for non-smooth $L_1$)** tells you *which* optimizer to pick for *which* problem structure.

---

## 2. Linear Algebra Identities & Matrix Calculus (Chapter 7)

### 2.1 SVD, Spectral Theorem, and Conditioning (Ch. 7.4–7.6)
- **Spectral Theorem:** Any real symmetric matrix $A = A^T \in \mathbb{R}^{D \times D}$ factors as $A = Q \Lambda Q^T$ ($Q^T Q = I$, $\Lambda$ real diagonal). $A \succ 0$ (PD) iff all $\lambda_i > 0$; $A \succeq 0$ (PSD) iff all $\lambda_i \ge 0$.
- **SVD:** Any $A \in \mathbb{R}^{M \times N}$ factors as $A = U \Sigma V^T$ with singular values $\sigma_1 \ge \dots \ge \sigma_r > 0$.
- **Condition Number:** $\kappa_2(A) = \frac{\sigma_{\max}(A)}{\sigma_{\min}(A)}$. Solving linear systems with $\kappa = 10^8$ loses 8 digits of floating-point accuracy; **QR** or **SVD** avoids squaring $\kappa(A^T A) = \kappa(A)^2$!

### 2.2 Sherman-Morrison-Woodbury Matrix Inversion Lemma (Ch. 7.3.1)
Let $A \in \mathbb{R}^{n \times n}$, $C \in \mathbb{R}^{k \times k}$ be invertible, and $U \in \mathbb{R}^{n \times k}, V \in \mathbb{R}^{k \times n}$:

$$
(A + U C V)^{-1} = A^{-1} - A^{-1} U \big(C^{-1} + V A^{-1} U\big)^{-1} V A^{-1}
$$

**Step-by-Step Proof:** Multiply $(A + U C V)$ on the left of the RHS:

$$
\begin{aligned}
&(A + UCV)\Big(A^{-1} - A^{-1}U(C^{-1} + VA^{-1}U)^{-1}VA^{-1}\Big) \\
&= I + UCV A^{-1} - U(C^{-1} + VA^{-1}U)^{-1}VA^{-1} - UCVA^{-1}U(C^{-1} + VA^{-1}U)^{-1}VA^{-1} \\
&= I + UCVA^{-1} - U\Big(I + C V A^{-1} U\Big)(C^{-1} + VA^{-1}U)^{-1}VA^{-1} \\
&= I + UCVA^{-1} - U C\Big(C^{-1} + V A^{-1} U\Big)(C^{-1} + VA^{-1}U)^{-1}VA^{-1} \\
&= I + UCVA^{-1} - UCVA^{-1} = I
\end{aligned}
$$

**Push-Through Corollary (Ridge / Kernel Trick):** Setting $A = \lambda I_D, C = I_N, U = X^T, V = X$:

$$
(X^T X + \lambda I_D)^{-1} X^T = X^T (X X^T + \lambda I_N)^{-1}
$$

When features $D = 100{,}000$ and samples $N = 200$, inverting $N \times N$ instead of $D \times D$ is **$125{,}000{,}000\times$ fewer FLOPs**!

### 2.3 Matrix Determinant Lemma & Block Schur Complement
- **Matrix Determinant Lemma:**

$$
\det(A + U C V) = \det\big(C^{-1} + V A^{-1} U\big)\,\det(C)\,\det(A)
$$

- **Block Matrix Inverse (Schur Complement):** For $M = \begin{bmatrix} A & B \\ C & D \end{bmatrix}$ with Schur complement $S = D - C A^{-1} B$:

$$
\det(M) = \det(A)\det(S)
$$

Used directly in Gaussian Process log-marginal likelihood and Gaussian conditioning!

---

## 3. Continuous Optimization (Chapter 8)

```mermaid
flowchart LR
    Problem["min f(x) + g(x)"] -->|"Smooth Convex"| GD["Gradient Descent / Nesterov / L-BFGS"]
    Problem -->|"Smooth + L1 Nonsmooth"| Prox["Proximal Gradient (ISTA / FISTA): Soft-Thresholding"]
    Problem -->|"Constrained Convex"| KKT["Lagrange Duality & KKT Conditions"]
    Problem -->|"Non-convex Deep Nets"| SGD["Mini-Batch SGD + Momentum / Adam / AdamW"]
```

### 3.1 First-Order vs. Second-Order Methods (Ch. 8.2–8.3)
- **Gradient Descent:** $\mathbf{x}_{t+1} = \mathbf{x}_t - \eta \nabla f(\mathbf{x}_t)$. Converges at $O(1/T)$ for $L$-smooth convex, and $O(\kappa \log(1/\epsilon))$ for $\mu$-strongly convex.
- **Newton's Method:** Minimizes the second-order Taylor quadratic $\nabla^2 f(\mathbf{x}_t)^{-1} \nabla f(\mathbf{x}_t)$, achieving **quadratic convergence** near $\mathbf{x}^*$—but costs $O(D^3)$ per step!
- **Quasi-Newton (BFGS / L-BFGS):** Approximates $H_t^{-1}$ using only the last $m \approx 10$ gradient differences $(\mathbf{s}_k, \mathbf{y}_k) = (\mathbf{x}_{k+1}-\mathbf{x}_k,\; \nabla f_{k+1} - \nabla f_k)$ in $O(m D)$ time! Ideal for full-batch Logistic Regression, GPs, and PINNs.

### 3.2 Proximal Gradient Descent & Soft-Thresholding (Ch. 8.5)
For composite objective $\min_{\mathbf{w}} f(\mathbf{w}) + g(\mathbf{w})$ where $f$ is $L$-smooth (e.g., $\frac{1}{2}\|X\mathbf{w} - \mathbf{y}\|_2^2$) and $g(\mathbf{w}) = \lambda \|\mathbf{w}\|_1$ is non-differentiable at $0$:
**ISTA** alternates a gradient step on $f$ with the **proximal operator** of $g$:

$$
\mathbf{w}_{t+1} = \text{prox}_{\eta g}\big(\mathbf{w}_t - \eta \nabla f(\mathbf{w}_t)\big), \qquad \text{prox}_{\eta g}(\mathbf{z}) = \arg\min_{\mathbf{w}} \left\{\frac{1}{2}\|\mathbf{w} - \mathbf{z}\|_2^2 + \eta g(\mathbf{w})\right\}
$$

For $g(\mathbf{w}) = \lambda \|\mathbf{w}\|_1$, this decouples across every coordinate $j$ into $\min_w \frac{1}{2}(w - z_j)^2 + \eta\lambda |w|$. Checking subgradients at $w > 0, w < 0, w = 0$ yields the closed-form **Soft-Thresholding Operator**:

$$
\mathcal{S}_{\eta\lambda}(z_j) = \text{sign}(z_j) \max\big(|z_j| - \eta\lambda,\; 0\big)
$$

**FISTA (Beck & Teboulle, 2009)** adds Nesterov momentum to ISTA, accelerating convex convergence from $O(1/T)$ to **$O(1/T^2)$**!

---

## 4. Worked Numericals

### Numerical 1: Rank-1 Sherman-Morrison Inverse
Let $A = 2 I_2$ ($A^{-1} = 0.5 I_2$) and $\mathbf{u} = \mathbf{v} = [2, 2]^T$. Compute $(A + \mathbf{u}\mathbf{v}^T)^{-1}$ using Sherman-Morrison.

**Solution:**
1. $A^{-1}\mathbf{u} = 0.5[2, 2]^T = [1, 1]^T$.
2. Denominator: $1 + \mathbf{v}^T A^{-1} \mathbf{u} = 1 + [2, 2]\cdot[1, 1]^T = 1 + 4 = 5$.
3. Numerator matrix: $(A^{-1}\mathbf{u})(\mathbf{v}^T A^{-1}) = \begin{bmatrix} 1 \\ 1 \end{bmatrix}\begin{bmatrix} 1 & 1 \end{bmatrix} = \begin{bmatrix} 1 & 1 \\ 1 & 1 \end{bmatrix}$.
4. Result:

$$
(A + \mathbf{u}\mathbf{v}^T)^{-1} = \begin{bmatrix} 0.5 & 0 \\ 0 & 0.5 \end{bmatrix} - \frac{1}{5}\begin{bmatrix} 1 & 1 \\ 1 & 1 \end{bmatrix} = \begin{bmatrix} 0.3 & -0.2 \\ -0.2 & 0.3 \end{bmatrix}
$$

### Numerical 2: ISTA Step for $L_1$ Lasso
Suppose $\mathbf{w}_t = [1.0, 0.2]^T$, $\nabla f(\mathbf{w}_t) = [-1.0, 1.5]^T$, step size $\eta = 0.2$, and $L_1$ weight $\lambda = 1.0$ (threshold $\tau = \eta\lambda = 0.2$). Compute $\mathbf{w}_{t+1}$.

**Solution:**
1. Gradient step: $\mathbf{z} = [1.0, 0.2]^T - 0.2[-1.0, 1.5]^T = [1.2, -0.1]^T$.
2. Soft-threshold with $\tau = 0.2$:
   - $w_{t+1, 1} = \mathcal{S}_{0.2}(1.2) = 1.2 - 0.2 = \mathbf{1.0}$.
   - $w_{t+1, 2} = \mathcal{S}_{0.2}(-0.1) = \mathbf{0.0}$ (since $|-0.1| \le 0.2$!).

---

## 5. Common Pitfalls & Summary Checklist

- **Pitfall 1 — Forming $X^T X$ Directly:** Forming normal equations squares $\kappa(X)$ and breaks down when $X$ is nearly collinear; prefer QR/SVD for OLS or Woodbury for $D \gg N$ Ridge.
- **Pitfall 2 — L-BFGS on Noisy Mini-Batches:** L-BFGS relies on consistent curvature pairs $(\mathbf{s}_k, \mathbf{y}_k)$; mini-batch noise corrupts secant approximations unless batch sizes are huge or full-batch.

**Checklist:**
- [ ] Derive Woodbury identity and push-through identity $(X^T X + \lambda I)^{-1}X^T = X^T(XX^T + \lambda I)^{-1}$.
- [ ] Derive ISTA Soft-Thresholding from the proximal operator of $\|\mathbf{w}\|_1$.
- [ ] Run [ch07_08_opt_pytorch.py](ch07_08_opt_pytorch.py) to verify Woodbury, Matrix Determinant Lemma, and Soft-Thresholding.
