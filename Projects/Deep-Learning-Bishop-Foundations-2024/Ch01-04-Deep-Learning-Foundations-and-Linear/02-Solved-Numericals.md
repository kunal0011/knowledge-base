# Chapters 1–4: Solved Numericals

## Numerical 1: Gaussian MLE Precision & Optimal Weights
Suppose we fit $y(x) = w_0 + w_1 x$ to points $(0, 1)$, $(1, 3)$, $(2, 5)$ with slight noise $(0, 1.1)$, $(1, 2.9)$, $(2, 5.0)$:
- Design matrix $\boldsymbol{\Phi} = \begin{bmatrix} 1 & 0 \\ 1 & 1 \\ 1 & 2 \end{bmatrix}$, $\mathbf{t} = \begin{bmatrix} 1.1 \\ 2.9 \\ 5.0 \end{bmatrix}$.
- $\boldsymbol{\Phi}^\top \boldsymbol{\Phi} = \begin{bmatrix} 3 & 3 \\ 3 & 5 \end{bmatrix}$, $(\boldsymbol{\Phi}^\top \boldsymbol{\Phi})^{-1} = \frac{1}{6}\begin{bmatrix} 5 & -3 \\ -3 & 3 \end{bmatrix}$.
- $\boldsymbol{\Phi}^\top \mathbf{t} = \begin{bmatrix} 9.0 \\ 12.9 \end{bmatrix}$.
- $\mathbf{w}_{\text{MLE}} = \frac{1}{6}\begin{bmatrix} 45 - 38.7 \\ -27 + 38.7 \end{bmatrix} = \begin{bmatrix} 1.05 \\ 1.95 \end{bmatrix}$.
- Predictions $\hat{\mathbf{t}} = [1.05, 3.00, 4.95]^\top$. Residuals $\mathbf{e} = [0.05, -0.10, 0.05]^\top$, $\sum e_n^2 = 0.015$.
- $\hat{\sigma}^2_{\text{MLE}} = \frac{0.015}{3} = 0.005$, so $\hat{\beta}_{\text{MLE}} = 200$.

## Numerical 2: Stable Softmax, Cross-Entropy & Logit Gradient
Given logits $\mathbf{a} = [2.0, 1.0, 0.1]$ and true one-hot label $\mathbf{t} = [1, 0, 0]$:
1. Shift by $c = 2.0$: $\mathbf{a} - c = [0.0, -1.0, -1.9]$.
2. Exponentials: $[1.0, 0.36788, 0.14957]$, sum $= 1.51745$.
3. Probabilities $\mathbf{y} = [0.65900, 0.24243, 0.09857]$.
4. Cross-entropy loss: $E = -\ln(0.65900) = 0.41703$.
5. Gradient w.r.t. logits: $\nabla_{\mathbf{a}} E = \mathbf{y} - \mathbf{t} = [-0.34100, 0.24243, 0.09857]$.

## Numerical 3: MAP Weight Decay Effect
With prior precision $\alpha = 1.0$, likelihood precision $\beta = 2.0$ ($\lambda = \alpha/\beta = 0.5$), and the same $\boldsymbol{\Phi}, \mathbf{t}$:
$$\mathbf{w}_{\text{MAP}} = (\boldsymbol{\Phi}^\top \boldsymbol{\Phi} + \lambda \mathbf{I})^{-1} \boldsymbol{\Phi}^\top \mathbf{t} = \begin{bmatrix} 3.5 & 3 \\ 3 & 5.5 \end{bmatrix}^{-1} \begin{bmatrix} 9.0 \\ 12.9 \end{bmatrix}.$$
Determinant $= 3.5(5.5) - 9 = 10.25$. Thus $\mathbf{w}_{\text{MAP}} = \frac{1}{10.25}\begin{bmatrix} 49.5 - 38.7 \\ -27 + 45.15 \end{bmatrix} = \begin{bmatrix} 1.0537 \\ 1.7707 \end{bmatrix}$, shrinking the slope from $1.95$ toward $0$.
