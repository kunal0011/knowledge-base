# Chapters 1–5: Solved Numericals

## Numerical 1: Condition Number & Optimal Gradient Step Size
Suppose $f(x_1, x_2) = \frac{1}{2}(10 x_1^2 + x_2^2)$, so $\mathbf{H} = \begin{bmatrix} 10 & 0 \\ 0 & 1 \end{bmatrix}$.
- Condition number: $\kappa(\mathbf{H}) = \frac{10}{1} = 10$.
- Maximum stable GD step size: $\epsilon_{\max} = \frac{2}{\lambda_{\max}} = \frac{2}{10} = 0.2$.
- At $\mathbf{x}_0 = [1, 1]^\top$: gradient $\mathbf{g} = [10, 1]^\top$, $\|\mathbf{g}\|^2 = 101$.
- Curvature along $\mathbf{g}$: $\mathbf{g}^\top \mathbf{H} \mathbf{g} = 10(100) + 1(1) = 1001$.
- Optimal 1-step learning rate: $\epsilon^* = \frac{101}{1001} \approx 0.10090$.

## Numerical 2: Moore-Penrose Pseudoinverse for Minimum-Norm Underdetermined Fit
Solve $x_1 + 2x_2 = 5$, i.e. $\mathbf{A} = \begin{bmatrix} 1 & 2 \end{bmatrix}$, $\mathbf{b} = [5]$:
- $\mathbf{A}\mathbf{A}^\top = [1^2 + 2^2] = [5]$.
- $\mathbf{A}^+ = \mathbf{A}^\top(\mathbf{A}\mathbf{A}^\top)^{-1} = \frac{1}{5}\begin{bmatrix} 1 \\ 2 \end{bmatrix} = \begin{bmatrix} 0.2 \\ 0.4 \end{bmatrix}$.
- Minimum-norm solution: $\mathbf{x}^* = \mathbf{A}^+ \mathbf{b} = \begin{bmatrix} 1.0 \\ 2.0 \end{bmatrix}$ (satisfies $1 + 2(2) = 5$ with $\|\mathbf{x}^*\|_2 = \sqrt{5}$).

## Numerical 3: Log-Sum-Exp Stability
For $\mathbf{z} = [1000, 1001, 999]$:
- $a = \max(\mathbf{z}) = 1001$.
- $\mathbf{z} - a = [-1, 0, -2]$.
- $\text{LSE}(\mathbf{z}) = 1001 + \ln(e^{-1} + 1 + e^{-2}) = 1001 + \ln(1.50321) = 1001.40761$.
