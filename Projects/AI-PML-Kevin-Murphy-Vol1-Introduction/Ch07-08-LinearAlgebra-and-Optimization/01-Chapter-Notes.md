# Chapters 7–8: Linear Algebra Identities and First/Second-Order Optimization

| Field | Details |
| :--- | :--- |
| **Module** | [README](../README.md) |
| **Book Chapters** | Kevin P. Murphy, *Probabilistic Machine Learning: An Introduction* (Vol. 1, MIT Press, 2022), Part II (Ch. 7–8) |
| **Prerequisites** | [AI-Linear-Algebra-Gilbert-Strang](../../AI-Linear-Algebra-Gilbert-Strang/README.md), [AI-Convex-Optimization-Boyd-Vandenberghe](../../AI-Convex-Optimization-Boyd-Vandenberghe/README.md) |
| **Companion Lab** | [ch07_08_opt_pytorch.py](ch07_08_opt_pytorch.py) |
| **Quiz & Solutions** | [02-Quiz-and-Solutions.md](02-Quiz-and-Solutions.md) |
| **Key Concepts** | SVD, Condition Number, Sherman-Morrison-Woodbury Identity, Matrix Determinant Lemma, Schur Complement, L-BFGS, Proximal Gradient (ISTA/FISTA) |

---

## 1. Chapter Overview & Visual Architecture

Part II's mathematical engine room provides the linear algebra and continuous optimization tools required by every model in Parts II–V. Chapter 7 develops matrix factorizations and block/low-rank inversion identities that turn $O(D^3)$ bottlenecks into $O(N^3)$ or $O(K^3)$ operations. Chapter 8 classifies continuous optimization problems—smooth convex, composite non-smooth ($L_1$), constrained, and non-convex—and matches each to the right solver.

```mermaid
flowchart LR
    Problem["Objective min f(x) + g(x)"] -->|"Smooth Convex"| GD["Gradient Descent / Nesterov / L-BFGS"]
    Problem -->|"Smooth + L1 Nonsmooth"| Prox["Proximal Gradient (ISTA / FISTA): Soft-Thresholding"]
    Problem -->|"Constrained Convex"| KKT["Lagrange Duality & KKT Conditions"]
    Problem -->|"Non-convex Deep Nets"| SGD["Mini-Batch SGD + Momentum / Adam / AdamW"]
    LA["Ch. 7: Woodbury & Schur Complement"] -.->|"O(D^3) -> O(N^3) Speedup"| GD
```

---

## 2. Beginner Intuition ("Why This Exists")

- **Why matrix identities matter (Ch. 7):** In Bayesian inference, Gaussian Processes, and second-order optimizers, we constantly invert and compute determinants of matrices of the form $(A + U C V) \in \mathbb{R}^{D \times D}$. Direct inversion costs $O(D^3)$—when $D = 50{,}000$, $D^3 \approx 10^{14}$ ops is intractable. The **Woodbury Matrix Identity** and **Matrix Determinant Lemma** flip an $O(D^3)$ bottleneck into $O(K^3)$ (where $K = N \ll D$).
- **Why one optimizer does not fit all (Ch. 8):** Plain gradient descent oscillates on ill-conditioned valleys ($\kappa \gg 1$) and cannot differentiate $|w_j|$ at $0$. Knowing when to use **L-BFGS** (full-batch smooth convex), **ISTA/FISTA** (sparse $L_1$), or **SGD/AdamW** (noisy mini-batch non-convex) determines whether training converges in seconds or diverges.

---

## 3. Core Mathematics & Derivations

### 3.1 SVD, Spectral Theorem, and Conditioning (Ch. 7.4–7.6)

- **Spectral Theorem:** Any real symmetric matrix $A = A^T \in \mathbb{R}^{D \times D}$ factors as $A = Q \Lambda Q^T$ ($Q^T Q = I_D$, $\Lambda$ real diagonal). $A \succ 0$ (PD) iff all $\lambda_i > 0$; $A \succeq 0$ (PSD) iff all $\lambda_i \ge 0$.
- **SVD:** Any $A \in \mathbb{R}^{M \times N}$ factors as $A = U \Sigma V^T$ ($U \in \mathbb{R}^{M \times M}$, $\Sigma \in \mathbb{R}^{M \times N}$, $V \in \mathbb{R}^{N \times N}$) with singular values $\sigma_1 \ge \dots \ge \sigma_r > 0$.
- **Condition Number:** $\kappa_2(A) = \frac{\sigma_{\max}(A)}{\sigma_{\min}(A)}$. Solving linear systems with $\kappa = 10^8$ loses 8 digits of floating-point accuracy; **QR** or **SVD** avoids squaring $\kappa(A^T A) = \kappa(A)^2$.

### 3.2 Sherman-Morrison-Woodbury Matrix Inversion Lemma (Ch. 7.3.1)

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

**Push-Through Corollary (Ridge / Kernel Trick):** Setting $A = \lambda I_D, C = I_N, U = X^T \in \mathbb{R}^{D \times N}, V = X \in \mathbb{R}^{N \times D}$:

$$
(X^T X + \lambda I_D)^{-1} X^T = X^T (X X^T + \lambda I_N)^{-1}
$$

When features $D = 100{,}000$ and samples $N = 200$, inverting $N \times N$ instead of $D \times D$ is **$125{,}000{,}000\times$ fewer FLOPs**.

### 3.3 Matrix Determinant Lemma & Block Schur Complement

- **Matrix Determinant Lemma:**

$$
\det(A + U C V) = \det\big(C^{-1} + V A^{-1} U\big)\,\det(C)\,\det(A)
$$

- **Block Matrix Inverse (Schur Complement):** For $M = \begin{bmatrix} A & B \\ C & D \end{bmatrix}$ with Schur complement $S = D - C A^{-1} B$:

$$
\det(M) = \det(A)\det(S)
$$

Used directly in Gaussian Process log-marginal likelihood and Gaussian conditioning.

### 3.4 First-Order vs. Second-Order Optimization (Ch. 8.2–8.3)

- **Gradient Descent:** $\mathbf{x}_{t+1} = \mathbf{x}_t - \eta \nabla f(\mathbf{x}_t)$ ($\mathbf{x}_t \in \mathbb{R}^D$). Converges at $O(1/T)$ for $L$-smooth convex functions, and $O(\kappa \log(1/\epsilon))$ for $\mu$-strongly convex functions ($\kappa = L/\mu$).
- **Newton's Method:** Minimizes the second-order Taylor quadratic via $\mathbf{x}_{t+1} = \mathbf{x}_t - \big(\nabla^2 f(\mathbf{x}_t)\big)^{-1} \nabla f(\mathbf{x}_t)$, achieving **quadratic convergence** near $\mathbf{x}^*$—but costs $O(D^3)$ per step.
- **Quasi-Newton (BFGS / L-BFGS):** Approximates $H_t^{-1}$ using only the last $m \approx 10$ gradient differences $(\mathbf{s}_k, \mathbf{y}_k) = (\mathbf{x}_{k+1}-\mathbf{x}_k,\; \nabla f_{k+1} - \nabla f_k)$ in $O(m D)$ time. Ideal for full-batch Logistic Regression, GPs, and PINNs.

### 3.5 Proximal Gradient Descent & Soft-Thresholding (Ch. 8.5)

For composite objective $\min_{\mathbf{w}} f(\mathbf{w}) + g(\mathbf{w})$ where $f$ is $L$-smooth (e.g., $\frac{1}{2}\Vert X\mathbf{w} - \mathbf{y}\Vert_2^2$) and $g(\mathbf{w}) = \lambda \Vert \mathbf{w}\Vert_1$ is non-differentiable at $0$, **ISTA** alternates a gradient step on $f$ with the **proximal operator** of $g$:

$$
\mathbf{w}_{t+1} = \text{prox}_{\eta g}\big(\mathbf{w}_t - \eta \nabla f(\mathbf{w}_t)\big), \qquad \text{prox}_{\eta g}(\mathbf{z}) = \arg\min_{\mathbf{w}} \left\{\frac{1}{2}\Vert \mathbf{w} - \mathbf{z}\Vert_2^2 + \eta g(\mathbf{w})\right\}
$$

For $g(\mathbf{w}) = \lambda \Vert \mathbf{w}\Vert_1$, this decouples across every coordinate $j$ into $\min_w \frac{1}{2}(w - z_j)^2 + \eta\lambda |w|$. Checking subgradients at $w > 0, w < 0, w = 0$ yields the closed-form **Soft-Thresholding Operator**:

$$
\mathcal{S}_{\eta\lambda}(z_j) = \text{sign}(z_j) \max\big(|z_j| - \eta\lambda,\; 0\big)
$$

**FISTA (Beck & Teboulle, 2009)** adds Nesterov momentum to ISTA, accelerating convex convergence from $O(1/T)$ to **$O(1/T^2)$**.

### 3.6 Worked Numericals

#### Numerical 1: Rank-1 Sherman-Morrison Inverse
Let $A = 2 I_2$ ($A^{-1} = 0.5 I_2$) and $\mathbf{u} = \mathbf{v} = [2, 2]^T$. Compute $(A + \mathbf{u}\mathbf{v}^T)^{-1}$ using Sherman-Morrison.

**Solution:**
1. $A^{-1}\mathbf{u} = 0.5[2, 2]^T = [1, 1]^T$.
2. Denominator: $1 + \mathbf{v}^T A^{-1} \mathbf{u} = 1 + [2, 2]\cdot[1, 1]^T = 1 + 4 = 5$.
3. Numerator matrix: $(A^{-1}\mathbf{u})(\mathbf{v}^T A^{-1}) = \begin{bmatrix} 1 \\ 1 \end{bmatrix}\begin{bmatrix} 1 & 1 \end{bmatrix} = \begin{bmatrix} 1 & 1 \\ 1 & 1 \end{bmatrix}$.
4. Result:

$$
(A + \mathbf{u}\mathbf{v}^T)^{-1} = \begin{bmatrix} 0.5 & 0 \\ 0 & 0.5 \end{bmatrix} - \frac{1}{5}\begin{bmatrix} 1 & 1 \\ 1 & 1 \end{bmatrix} = \begin{bmatrix} 0.3 & -0.2 \\ -0.2 & 0.3 \end{bmatrix}
$$

#### Numerical 2: ISTA Step for $L_1$ Lasso
Suppose $\mathbf{w}_t = [1.0, 0.2]^T$, $\nabla f(\mathbf{w}_t) = [-1.0, 1.5]^T$, step size $\eta = 0.2$, and $L_1$ weight $\lambda = 1.0$ (threshold $\tau = \eta\lambda = 0.2$). Compute $\mathbf{w}_{t+1}$.

**Solution:**
1. Gradient step: $\mathbf{z} = [1.0, 0.2]^T - 0.2[-1.0, 1.5]^T = [1.2, -0.1]^T$.
2. Soft-threshold with $\tau = 0.2$:
   - $w_{t+1, 1} = \mathcal{S}_{0.2}(1.2) = 1.2 - 0.2 = \mathbf{1.0}$.
   - $w_{t+1, 2} = \mathcal{S}_{0.2}(-0.1) = \mathbf{0.0}$ (since $|-0.1| \le 0.2$).

---

## 4. Algorithms, Failure Modes & Edge Cases

### 4.1 ISTA / FISTA Algorithm (Composite $L_1$ Optimization)
1. Initialize $\mathbf{w}_0 = \mathbf{z}_0 \in \mathbb{R}^D$, $t_0 = 1$, step size $\eta \le 1/L$ (where $L = \sigma_{\max}(X)^2$ for squared loss).
2. Compute gradient step $\mathbf{u}_k = \mathbf{z}_k - \eta \nabla f(\mathbf{z}_k)$.
3. Apply coordinate-wise soft-thresholding $\mathbf{w}_{k+1} = \mathcal{S}_{\eta\lambda}(\mathbf{u}_k)$.
4. (FISTA) Update momentum $t_{k+1} = \frac{1 + \sqrt{1 + 4t_k^2}}{2}$ and $\mathbf{z}_{k+1} = \mathbf{w}_{k+1} + \frac{t_k - 1}{t_{k+1}}(\mathbf{w}_{k+1} - \mathbf{w}_k)$.

### 4.2 Failure Modes & Edge Cases

- **Pitfall 1 — Forming $X^T X$ Directly:** Forming normal equations squares $\kappa(X)$ and breaks down when $X$ is nearly collinear; prefer QR/SVD for OLS or Woodbury for $D \gg N$ Ridge.
- **Pitfall 2 — L-BFGS on Noisy Mini-Batches:** L-BFGS relies on consistent curvature pairs $(\mathbf{s}_k, \mathbf{y}_k)$; mini-batch noise corrupts secant approximations unless batch sizes are huge or full-batch.
- **Pitfall 3 — Step Size $\eta > 2/L$ in Gradient Descent:** Exceeding the smoothness bound $2/L$ causes oscillations and divergence even on strictly convex quadratics.

---

## 5. Lab & Companion Walkthrough

- **PyTorch Verification Lab ([ch07_08_opt_pytorch.py](ch07_08_opt_pytorch.py)):** Verifies the Woodbury identity and Matrix Determinant Lemma against dense inversion/determinants, benchmarks $N \ll D$ push-through Ridge speedups, and runs ISTA soft-thresholding on a sparse Lasso problem.
- **Quiz & Solutions ([02-Quiz-and-Solutions.md](02-Quiz-and-Solutions.md)):** Practice problems on condition numbers, Schur complements, KKT conditions, and proximal operators.

---

## 6. Summary, Key Takeaways & Navigation

- **Woodbury & Push-Through:** Invert in the smaller dimension ($\min(N, D)$) to turn intractable $O(D^3)$ linear systems into fast $O(N^3)$ solves.
- **Conditioning Matters:** Avoid squaring $\kappa(X)$ via normal equations $X^T X$; use QR/SVD or preconditioning.
- **Match Solver to Structure:** Use L-BFGS for full-batch smooth convex objectives, ISTA/FISTA for non-smooth $L_1$ sparsity, and AdamW/SGD for noisy non-convex deep networks.

**Checklist:**
- [ ] Derive Woodbury identity and push-through identity $(X^T X + \lambda I)^{-1}X^T = X^T(XX^T + \lambda I)^{-1}$.
- [ ] Derive ISTA Soft-Thresholding from the proximal operator of $\Vert \mathbf{w}\Vert_1$.
- [ ] Run [ch07_08_opt_pytorch.py](ch07_08_opt_pytorch.py) to verify Woodbury, Matrix Determinant Lemma, and Soft-Thresholding.

---

← [Previous: Ch 4–6 Statistics, Decision & Info Theory](../Ch04-06-Statistics-Decision-InfoTheory/01-Chapter-Notes.md) | [Module Index](../README.md) | [Next: Ch 9–11 Linear & Generalized Models](../Ch09-11-Linear-and-Generalized-Models/01-Chapter-Notes.md) →
