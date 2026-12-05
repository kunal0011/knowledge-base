# Chapters 13–15: Solved Numericals

## Numerical 1: PPCA Marginal Covariance
Suppose $\mathbf{W} = \begin{bmatrix} 2 \\ 1 \end{bmatrix}$ and isotropic noise $\sigma^2 = 0.5$:
- $\mathbf{W}\mathbf{W}^\top = \begin{bmatrix} 4 & 2 \\ 2 & 1 \end{bmatrix}$.
- Marginal covariance $\mathbf{C} = \mathbf{W}\mathbf{W}^\top + \sigma^2 \mathbf{I}_2 = \begin{bmatrix} 4.5 & 2.0 \\ 2.0 & 1.5 \end{bmatrix}$.
- Eigenvalues of $\mathbf{W}\mathbf{W}^\top$ are $5$ and $0$, so eigenvalues of $\mathbf{C}$ are $5.5$ and $0.5$.

## Numerical 2: Contractive Autoencoder Jacobian Penalty
Let a 1-hidden-unit sigmoid encoder be $h = \sigma(\mathbf{w}^\top \mathbf{x} + b)$ with $\mathbf{w} = [2.0, -1.0]^\top$, $b = 0$, at $\mathbf{x} = [0.5, 1.0]^\top$:
1. Pre-activation $a = 2.0(0.5) - 1.0(1.0) = 0.0$.
2. Hidden activation $h = \sigma(0) = 0.5$, derivative $h(1-h) = 0.25$.
3. Encoder Jacobian $\frac{\partial h}{\partial \mathbf{x}} = h(1-h)\mathbf{w}^\top = 0.25[2.0, -1.0] = [0.5, -0.25]$.
4. CAE Frobenius norm squared: $\left\|\frac{\partial h}{\partial \mathbf{x}}\right\|_F^2 = 0.5^2 + (-0.25)^2 = 0.25 + 0.0625 = 0.3125$.
