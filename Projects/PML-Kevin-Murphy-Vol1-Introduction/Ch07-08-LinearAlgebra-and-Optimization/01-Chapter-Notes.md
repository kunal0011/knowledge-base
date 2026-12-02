# Chapters 7–8: Linear Algebra Identities and First/Second-Order Optimization

> **Book:** Kevin P. Murphy, *Probabilistic Machine Learning: An Introduction* (Vol. 1), Part II (Ch. 7–8)  
> **Companion Lab:** [ch07_08_opt_pytorch.py](ch07_08_opt_pytorch.py)

---

## 1. Key Intuition (Ch. 7–8)

In Ch. 7–8, Murphy builds the computational engine of probabilistic ML:
- **Linear Algebra (Ch. 7):** Why invert a $10{,}000 \times 10{,}000$ covariance matrix when you only performed a rank-5 update? The **Matrix Inversion Lemma (Woodbury Identity)** updates $(A + UCV)^{-1}$ in $O(k^3)$ instead of $O(n^3)$!
- **Optimization (Ch. 8):** How do we fit parameters $\boldsymbol{\theta}$? Convex problems allow **L-BFGS**, **Newton's Method**, and **Proximal Gradient** (for non-smooth $L_1$ Lasso!), while non-convex deep networks rely on **SGD with Momentum**, **Adam**, and **Cosine LR Schedules**.

---

## 2. Rigorous Mathematical Formulations & Derivations

### 2.1 Matrix Inversion Lemma (Sherman-Morrison-Woodbury Identity, Ch. 7.3)
Let $A \in \mathbb{R}^{n \times n}$, $C \in \mathbb{R}^{k \times k}$ be invertible, and $U \in \mathbb{R}^{n \times k}, V \in \mathbb{R}^{k \times n}$:
$$(A + U C V)^{-1} = A^{-1} - A^{-1} U \big(C^{-1} + V A^{-1} U\big)^{-1} V A^{-1}$$
**Proof (Verify by Direct Multiplication):**
Multiply $(A + U C V)$ by the RHS:
$$\begin{aligned}
&(A + UCV)\Big(A^{-1} - A^{-1}U(C^{-1} + VA^{-1}U)^{-1}VA^{-1}\Big) \\
&= I + UCV A^{-1} - U(C^{-1} + VA^{-1}U)^{-1}VA^{-1} - UCVA^{-1}U(C^{-1} + VA^{-1}U)^{-1}VA^{-1} \\
&= I + UCVA^{-1} - U\underbrace{\big(I + CVA^{-1}U\big)}_{= C(C^{-1} + VA^{-1}U)}(C^{-1} + VA^{-1}U)^{-1}VA^{-1} \\
&= I + UCVA^{-1} - UCVA^{-1} = I \qquad \blacksquare
\end{aligned}$$
**Special Case (Rank-1 Sherman-Morrison):** $(A + \mathbf{u}\mathbf{v}^T)^{-1} = A^{-1} - \frac{A^{-1}\mathbf{u}\mathbf{v}^T A^{-1}}{1 + \mathbf{v}^T A^{-1}\mathbf{u}}$.
**ML Payoff:** Ridge regression in $d > N$ ($d$ features, $N$ samples) swaps $(X^T X + \lambda I_d)^{-1} X^T$ ($O(d^3)$) for $X^T(X X^T + \lambda I_N)^{-1}$ ($O(N^3)$), enabling **Kernel Ridge Regression**!

### 2.2 Matrix Determinant Lemma
$$\det(A + U C V) = \det(C^{-1} + V A^{-1} U)\,\det(C)\,\det(A)$$
Used constantly in **Gaussian Process** log-marginal likelihood and **Bayesian Linear Regression**!

### 2.3 Proximal Gradient Descent & Soft Thresholding (Ch. 8.5)
For composite optimization $\min_{\mathbf{w}} f(\mathbf{w}) + g(\mathbf{w})$ where $f$ is $L$-smooth (e.g., $\frac{1}{2}\|X\mathbf{w} - \mathbf{y}\|_2^2$) and $g$ is convex but non-differentiable (e.g., $g(\mathbf{w}) = \lambda \|\mathbf{w}\|_1$), standard gradient descent fails at $w_j = 0$.
**ISTA (Iterative Shrinkage-Thresholding Algorithm)** takes a gradient step on $f$ followed by the **proximal operator** of $g$:
$$\mathbf{w}_{t+1} = \text{prox}_{\eta g}\big(\mathbf{w}_t - \eta \nabla f(\mathbf{w}_t)\big), \qquad \text{prox}_{\eta g}(\mathbf{z}) \triangleq \arg\min_{\mathbf{w}} \left\{\frac{1}{2}\|\mathbf{w} - \mathbf{z}\|_2^2 + \eta g(\mathbf{w})\right\}$$
For $g(\mathbf{w}) = \lambda \|\mathbf{w}\|_1$, this separates coordinate-wise and solves in closed form to the **Soft-Thresholding Operator**:
$$\mathcal{S}_{\eta\lambda}(z_j) = \text{sign}(z_j) \max\big(|z_j| - \eta\lambda,\; 0\big)$$
Any $|z_j| \le \eta\lambda$ is snapped to **exact zero**!

---

## 3. Worked Numericals

### Numerical 1: Sherman-Morrison Rank-1 Inverse Update
Let $A = I_2$ and $\mathbf{u} = \mathbf{v} = [1, 2]^T$. Compute $(I_2 + \mathbf{u}\mathbf{u}^T)^{-1}$ using Sherman-Morrison.

**Solution:**
1. $\mathbf{v}^T A^{-1} \mathbf{u} = \mathbf{u}^T \mathbf{u} = 1^2 + 2^2 = 5 \implies 1 + 5 = 6$.
2. $\mathbf{u}\mathbf{u}^T = \begin{bmatrix} 1 & 2 \\ 2 & 4 \end{bmatrix}$.
3. $(I_2 + \mathbf{u}\mathbf{u}^T)^{-1} = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix} - \frac{1}{6}\begin{bmatrix} 1 & 2 \\ 2 & 4 \end{bmatrix} = \frac{1}{6}\begin{bmatrix} 5 & -2 \\ -2 & 2 \end{bmatrix}$.

### Numerical 2: Soft-Thresholding (Proximal Step for $L_1$)
Given $\mathbf{z} = [1.5, -0.3, 0.8, -2.0]^T$ and threshold $\tau = \eta \lambda = 0.5$, compute $\mathcal{S}_{0.5}(\mathbf{z})$.

**Solution:**
- $1.5 \to 1.5 - 0.5 = 1.0$
- $-0.3 \to 0$ (since $|-0.3| \le 0.5$)
- $0.8 \to 0.8 - 0.5 = 0.3$
- $-2.0 \to -(2.0 - 0.5) = -1.5$
Result: $[1.0, 0.0, 0.3, -1.5]^T$.

---

## 4. Common Pitfalls & Summary Checklist

- **Pitfall 1 — Subgradient vs. Proximal for $L_1$:** Subgradient descent on $\|\mathbf{w}\|_1$ oscillates around $0$ and rarely hits exact sparsity; **Proximal Gradient (ISTA/FISTA)** produces exact zeros cleanly.
- **Checklist:** [ ] Verify Woodbury and Matrix Determinant Lemma; [ ] Derive soft-thresholding; [ ] Run [ch07_08_opt_pytorch.py](ch07_08_opt_pytorch.py).
