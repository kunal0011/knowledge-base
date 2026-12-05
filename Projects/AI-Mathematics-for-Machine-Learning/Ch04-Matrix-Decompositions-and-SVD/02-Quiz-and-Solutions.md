# Chapter 4: Quiz and Full Solutions

---

## Questions

1. **Trace & Determinant:** Let $A \in \mathbb{R}^{3 \times 3}$ have eigenvalues $2, -1, 5$. Compute $\operatorname{tr}(A^2)$ and $\det(A^{-1})$.
2. **SVD vs. Eigendecomposition:** Why does every real matrix $A \in \mathbb{R}^{m \times n}$ have an SVD, whereas only a subset of square matrices are diagonalizable?
3. **Cholesky Factorization:** Compute the Cholesky factor $L$ of $A = \begin{bmatrix} 9 & 6 & -3 \\ 6 & 20 & 2 \\ -3 & 2 & 6 \end{bmatrix}$.
4. **SVD Construction by Hand:** Find the full SVD $A = U \Sigma V^\top$ of $A = \begin{bmatrix} 1 & 1 \\ 0 & 0 \end{bmatrix}$.
5. **Tikhonov Regularization via SVD:** Using $A = U \Sigma V^\top$, show how ridge regression $\hat{x}_\lambda = (A^\top A + \lambda I)^{-1} A^\top b$ filters each singular component.
6. **Eckart-Young Bound:** A weight matrix $W \in \mathbb{R}^{1024 \times 1024}$ has singular values $\sigma_1 = \dots = \sigma_{16} = 4$ and $\sigma_{17} = \dots = \sigma_{1024} = 0.01$. What is the relative Frobenius error $\|W - \hat{W}_{16}\|_F / \|W\|_F$ of a rank-16 approximation?

---

## Full Solutions

### 1. Trace & Determinant
- Eigenvalues of $A^2$ are $2^2 = 4$, $(-1)^2 = 1$, $5^2 = 25$, so $\operatorname{tr}(A^2) = 4 + 1 + 25 = 30$.
- $\det(A) = 2 \cdot (-1) \cdot 5 = -10 \implies \det(A^{-1}) = \frac{1}{\det(A)} = -0.1$.

### 2. SVD vs. Eigendecomposition
- Eigendecomposition requires $A$ to be square and have $n$ linearly independent eigenvectors (defective matrices like $\begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix}$ fail).
- SVD only diagonalizes the symmetric PSD matrices $A^\top A$ and $A A^\top$, which **always** admit full orthonormal eigenbases by the Spectral Theorem, regardless of whether $A$ is rectangular or defective.

### 3. Cholesky Factorization
- $L_{11} = \sqrt{9} = 3$, $L_{21} = 6/3 = 2$, $L_{31} = -3/3 = -1$.
- $L_{22} = \sqrt{20 - 2^2} = 4$, $L_{32} = \frac{2 - (-1)(2)}{4} = 1$.
- $L_{33} = \sqrt{6 - (-1)^2 - 1^2} = 2$.
Thus $L = \begin{bmatrix} 3 & 0 & 0 \\ 2 & 4 & 0 \\ -1 & 1 & 2 \end{bmatrix}$.

### 4. SVD Construction by Hand
$A^\top A = \begin{bmatrix} 1 & 1 \\ 1 & 1 \end{bmatrix}$ has eigenvalues $\lambda_1 = 2, \lambda_2 = 0$, so $\sigma_1 = \sqrt{2}, \sigma_2 = 0$.
Right singular vectors: $v_1 = \frac{1}{\sqrt{2}}[1, 1]^\top$, $v_2 = \frac{1}{\sqrt{2}}[1, -1]^\top$.
Left singular vector: $u_1 = \frac{1}{\sigma_1} A v_1 = \frac{1}{\sqrt{2}} \cdot \frac{1}{\sqrt{2}} \begin{bmatrix} 2 \\ 0 \end{bmatrix} = \begin{bmatrix} 1 \\ 0 \end{bmatrix}$, and orthogonal completion $u_2 = \begin{bmatrix} 0 \\ 1 \end{bmatrix}$.
Thus $U = I_2$, $\Sigma = \begin{bmatrix} \sqrt{2} & 0 \\ 0 & 0 \end{bmatrix}$, $V = \frac{1}{\sqrt{2}} \begin{bmatrix} 1 & 1 \\ 1 & -1 \end{bmatrix}$.

### 5. Tikhonov Regularization via SVD
Substituting $A = U \Sigma V^\top$:

$$
\hat{x}_\lambda = (V \Sigma^\top \Sigma V^\top + \lambda V I V^\top)^{-1} V \Sigma^\top U^\top b = V (\Sigma^\top \Sigma + \lambda I)^{-1} \Sigma^\top U^\top b = \sum_{i=1}^r \frac{\sigma_i}{\sigma_i^2 + \lambda} (u_i^\top b) v_i
$$

When $\sigma_i \ll \sqrt{\lambda}$, the shrinkage factor $\frac{\sigma_i^2}{\sigma_i^2 + \lambda} \to 0$, suppressing noise amplification along ill-conditioned directions.

### 6. Eckart-Young Bound
- $\|W - \hat{W}_{16}\|_F^2 = (1024 - 16) \cdot (0.01)^2 = 1008 \cdot 10^{-4} = 0.1008$.
- $\|W\|_F^2 = 16 \cdot 4^2 + 0.1008 = 256.1008$.
- Relative error: $\sqrt{0.1008 / 256.1008} \approx 0.0198$ ($\approx 1.98\%$), using only $16(1024+1024)/1024^2 \approx 3.1\%$ of the parameters!
