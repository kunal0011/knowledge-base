# Chapters 6–8: Solved Numericals

## Numerical 1: Exact XOR Network with ReLU
Using $\mathbf{W} = \begin{bmatrix} 1 & 1 \\ 1 & 1 \end{bmatrix}$, $\mathbf{c} = \begin{bmatrix} 0 \\ -1 \end{bmatrix}$, $\mathbf{w}_{\text{out}} = \begin{bmatrix} 1 \\ -2 \end{bmatrix}$, $b = 0$:
- Input $(0, 0)$: $\mathbf{h} = \text{ReLU}([0, -1]) = [0, 0] \implies y = 0$.
- Input $(0, 1)$: $\mathbf{h} = \text{ReLU}([1, 0]) = [1, 0] \implies y = 1$.
- Input $(1, 0)$: $\mathbf{h} = \text{ReLU}([1, 0]) = [1, 0] \implies y = 1$.
- Input $(1, 1)$: $\mathbf{h} = \text{ReLU}([2, 1]) = [2, 1] \implies y = 1(2) - 2(1) = 0$.

## Numerical 2: L2 Shrinkage vs. L1 Sparsity (Quadratic Model)
Let $\mathbf{w}^* = [2.0, 0.2]^\top$, diagonal Hessian $\mathbf{H} = \text{diag}(10.0, 1.0)$, penalty $\alpha = 1.0$:
- **L2 weights:**
  $\tilde{w}_1 = \frac{10}{10 + 1}(2.0) = 1.8182$, $\tilde{w}_2 = \frac{1}{1 + 1}(0.2) = 0.1000$. (Both remain nonzero.)
- **L1 weights:**
  $\tilde{w}_1 = \max(2.0 - \frac{1.0}{10.0}, 0) = 1.9000$, $\tilde{w}_2 = \max(0.2 - \frac{1.0}{1.0}, 0) = 0.0$ (pruned to exact zero!).

## Numerical 3: FGSM Perturbation Amplification in High Dimensions
Suppose $\mathbf{w} \in \mathbb{R}^{1000}$ with every entry $w_i = 0.1$, and we perturb input $\mathbf{x}$ by $\boldsymbol{\eta} = \epsilon\,\text{sign}(\mathbf{w})$ with $\epsilon = 0.01$:
- Each coordinate changes by only $0.01$ (imperceptible!).
- Yet the linear activation shifts by $\mathbf{w}^\top \boldsymbol{\eta} = 1000 \times (0.1 \times 0.01) = +1.0$!
