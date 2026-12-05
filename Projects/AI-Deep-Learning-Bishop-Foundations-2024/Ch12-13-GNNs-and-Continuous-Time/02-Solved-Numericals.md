# Chapters 12–13: Solved Numericals

## Numerical 1: One GCN Propagation Step on a 3-Node Path Graph
Path graph $0 - 1 - 2$:
- $\mathbf{A} = \begin{bmatrix} 0 & 1 & 0 \\ 1 & 0 & 1 \\ 0 & 1 & 0 \end{bmatrix}$, $\tilde{\mathbf{A}} = \mathbf{A} + \mathbf{I} = \begin{bmatrix} 1 & 1 & 0 \\ 1 & 1 & 1 \\ 0 & 1 & 1 \end{bmatrix}$.
- Degrees $\tilde{\mathbf{d}} = [2, 3, 2]$, so $\tilde{\mathbf{D}}^{-1/2} = \text{diag}(1/\sqrt{2},\; 1/\sqrt{3},\; 1/\sqrt{2})$.
- Normalized propagation matrix $\hat{\mathbf{A}} = \tilde{\mathbf{D}}^{-1/2}\tilde{\mathbf{A}}\tilde{\mathbf{D}}^{-1/2}$:
  $$\hat{\mathbf{A}} = \begin{bmatrix} 1/2 & 1/\sqrt{6} & 0 \\ 1/\sqrt{6} & 1/3 & 1/\sqrt{6} \\ 0 & 1/\sqrt{6} & 1/2 \end{bmatrix} \approx \begin{bmatrix} 0.500 & 0.408 & 0 \\ 0.408 & 0.333 & 0.408 \\ 0 & 0.408 & 0.500 \end{bmatrix}.$$
- With scalar node features $\mathbf{h}^{(0)} = [1, 0, 2]^\top$ and $W = 1$:
  $\hat{\mathbf{A}}\mathbf{h}^{(0)} = [0.500,\; 0.408(1) + 0.408(2),\; 0.500(2)]^\top = [0.500,\; 1.2247,\; 1.000]^\top$.

## Numerical 2: Euler Integration of a Linear Neural ODE
Consider $\frac{dz}{dt} = -2z$ with $z(0) = 1.0$ up to $T = 1.0$:
- Exact continuous solution: $z(1) = e^{-2} = 0.13534$.
- Euler with $N = 2$ steps ($\Delta t = 0.5$): $z_{0.5} = 1 + 0.5(-2)(1) = 0$, $z_1 = 0$. (Huge step error!)
- Euler with $N = 10$ steps ($\Delta t = 0.1$): $z_1 = (1 - 0.2)^{10} = 0.8^{10} = 0.10737$.
- RK4 with $N = 10$ steps matches $e^{-2} = 0.135335$ to $> 6$ decimal places.
