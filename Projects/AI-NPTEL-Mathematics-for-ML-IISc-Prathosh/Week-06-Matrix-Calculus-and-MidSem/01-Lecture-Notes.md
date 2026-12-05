# Week 06: Matrix Calculus, Matrix Derivatives, and Mid-Sem Review

> **Course:** Mathematics for Machine Learning (IISc Bengaluru — Prof. A. P. Prathosh NPTEL Style)  
> **Prerequisites:** [Week 05: Multivariable Calculus](../Week-05-Multivariable-Calculus/01-Lecture-Notes.md)  
> **Companion Lab:** [week06_matrix_calc_pytorch.py](week06_matrix_calc_pytorch.py)

---

## 1. Intuition & Motivation (101 Story)

When deriving backpropagation in a neural network or maximum likelihood for a Multivariate Gaussian, you don't want to differentiate with respect to each scalar entry $W_{ij}$ one by one with messy $\sum_{i,j}$ double sums!
**Matrix Calculus** lets us differentiate scalar losses directly with respect to entire matrices $W$—for example, computing $\nabla_\Sigma \log \det(\Sigma) = \Sigma^{-T}$ or $\nabla_W \text{tr}(A W B) = A^T B^T$ in two lines of algebra.

The secret weapon of Matrix Calculus is the **Differential + Trace Trick** (Magnus & Neudecker): instead of guessing numerator vs. denominator layout conventions, compute the scalar differential $df = \text{tr}(G^T dX)$, and read off the gradient **$\nabla_X f = G$**!

---

## 2. Key Idea & Geometric Interpretation

### 2.1 Numerator vs. Denominator Layout (Why Consistency Matters)
In **Denominator Layout** (used throughout ML & PyTorch), the gradient $\nabla_X f$ has the **exact same shape** as $X$ ($m \times n$), so gradient descent $X \leftarrow X - \eta \nabla_X f$ is directly shape-compatible!

### 2.2 The Differential & Trace Trick ($df = \text{tr}(G^T dX) \implies \nabla_X f = G$)
For any scalar function $f(X)$ of a matrix $X \in \mathbb{R}^{m \times n}$, the first-order change is the Frobenius inner product:

$$
df = \sum_{i, j} \frac{\partial f}{\partial X_{ij}} dX_{ij} = \text{tr}\big((\nabla_X f)^T dX\big)
$$

Because `trace` is linear and cyclic ($\text{tr}(ABC) = \text{tr}(CAB)$) and invariant to transpose ($\text{tr}(M) = \text{tr}(M^T)$), we simply take $df$, wrap it in $\text{tr}(\cdot)$, cycle $dX$ to the right, and whatever sits to the left (transposed!) is $\nabla_X f$!

---

## 3. Mathematical Formulation & Complete Derivations

### 3.1 Essential Matrix Differential Rules
For constant matrices $A, B$ and variable $X$:
1. $d(AXB) = A (dX) B$
2. $d(X^T) = (dX)^T$
3. $d(XY) = (dX)Y + X(dY)$ (product rule — preserve order!)
4. **Matrix Inverse Differential:** Differentiate $X X^{-1} = I$:

$$
(dX) X^{-1} + X d(X^{-1}) = 0 \implies d(X^{-1}) = -X^{-1} (dX) X^{-1}
$$

5. **Log-Determinant Differential (Jacobi's Formula):**

$$
d(\log \det X) = \text{tr}(X^{-1} dX) \implies \nabla_X \log \det X = X^{-T}
$$

   *(Proof idea: around $X = I$, $\det(I + \epsilon M) = 1 + \epsilon \text{tr}(M) + O(\epsilon^2)$, so $d\log\det(I) = \text{tr}(dM)$; in general $\log\det(X + dX) - \log\det X = \log\det(I + X^{-1} dX) = \text{tr}(X^{-1} dX)$.)*

### 3.2 Deriving Four Classic ML Matrix Gradients
1. **Linear Trace $\nabla_X \text{tr}(AXB)$:**

$$
df = \text{tr}(A (dX) B) = \text{tr}(BA \, dX) = \text{tr}\big((A^T B^T)^T dX\big) \implies \nabla_X \text{tr}(AXB) = A^T B^T
$$

2. **Frobenius Least Squares $\nabla_W \frac{1}{2}\|XW - Y\|_F^2$:**
   Using $\|M\|_F^2 = \text{tr}(M^T M)$:

$$
df = \frac{1}{2}\text{tr}\big(d(XW-Y)^T(XW-Y) + (XW-Y)^T d(XW-Y)\big) = \text{tr}\big((XW - Y)^T X\, dW\big)
$$

   Cycle $X^T(XW - Y)$: $\nabla_W f = X^T(XW - Y)$!
3. **Quadratic Form in $X$: $\nabla_X (\mathbf{a}^T X \mathbf{b})$:**
   Notice $\mathbf{a}^T X \mathbf{b} = \text{tr}(\mathbf{a}^T X \mathbf{b}) = \text{tr}(\mathbf{b}\mathbf{a}^T X)$, so $\nabla_X (\mathbf{a}^T X \mathbf{b}) = \mathbf{a}\mathbf{b}^T$.
4. **Gaussian Precision MLE $\nabla_\Sigma \big(\log\det\Sigma + \text{tr}(\Sigma^{-1} S)\big)$** (where $S = S^T$):

$$
\begin{aligned}
df &= \text{tr}(\Sigma^{-1} d\Sigma) + \text{tr}\big(d(\Sigma^{-1}) S\big) \\
&= \text{tr}(\Sigma^{-1} d\Sigma) - \text{tr}(\Sigma^{-1} (d\Sigma) \Sigma^{-1} S) \\
&= \text{tr}\Big((\Sigma^{-1} - \Sigma^{-1} S \Sigma^{-1}) d\Sigma\Big)
\end{aligned}
$$

   Setting $\nabla_\Sigma f = \mathbf{0}$ (and using $\Sigma^T = \Sigma$) gives $\Sigma^{-1} = \Sigma^{-1} S \Sigma^{-1} \implies \hat{\Sigma} = S$ (the sample covariance is the exact MLE!).

---

## 4. Research Context & Landmark References

| Reference | Authors / Year | Relevance to ML |
| :--- | :--- | :--- |
| **The Matrix Cookbook** | Petersen & Pedersen (2012) | Standard cheat-sheet of matrix identities, trace derivatives, and log-det rules. |
| **Matrix Differential Calculus** | Magnus & Neudecker (2019) | Rigorous foundation of the $df = \text{tr}(G^T dX)$ method. |

---

## 5. Worked Numericals

### Numerical 1: Gradient of $\text{tr}(A X^T B)$
Compute $\nabla_X \text{tr}(A X^T B)$ for general matrices $A, B$.

**Solution:**

$$
df = \text{tr}\big(A (dX)^T B\big) = \text{tr}\big(B A (dX)^T\big) = \text{tr}\big((BA (dX)^T)^T\big) = \text{tr}\big((dX) A^T B^T\big) = \text{tr}\big(A^T B^T dX\big)
$$

Comparing with $\text{tr}(G^T dX)$, we get $G^T = A^T B^T \implies \nabla_X \text{tr}(A X^T B) = (A^T B^T)^T = B A$.

### Numerical 2: Evaluating $\nabla_X \log\det(X)$ at a $2 \times 2$ Matrix
Let $X = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$. Compute $\nabla_X \log\det(X)$.

**Solution:**
$\nabla_X \log\det(X) = X^{-T}$. Since $X$ is symmetric with $\det(X) = 4 - 1 = 3$:

$$
X^{-T} = X^{-1} = \frac{1}{3}\begin{bmatrix} 2 & -1 \\ -1 & 2 \end{bmatrix}
$$

---

### Numerical 3: Quadratic Form Gradient $\nabla_{\mathbf{w}} \frac{1}{2}\|X\mathbf{w} - \mathbf{y}\|_2^2$

Let $X = \begin{bmatrix} 1 & 0 \\ 1 & 2 \end{bmatrix}$, $\mathbf{y} = [1, 5]^T$, and $\mathbf{w} = [1, 1]^T$. Compute $\nabla_{\mathbf{w}} f = X^T(X\mathbf{w} - \mathbf{y})$.

**Solution:**
1. Residual: $X\mathbf{w} - \mathbf{y} = [1, 3]^T - [1, 5]^T = [0, -2]^T$.
2. Gradient: $X^T [0, -2]^T = \begin{bmatrix} 1 & 1 \\ 0 & 2 \end{bmatrix}\begin{bmatrix} 0 \\ -2 \end{bmatrix} = \mathbf{[-2, -4]^T}$.

### Numerical 4: Frobenius Norm Derivative $\nabla_W \|A W\|_F^2$

Using $df = \text{tr}(2 (AW)^T A\, dW) = \text{tr}(2 W^T A^T A\, dW)$, we read off $\nabla_W \|AW\|_F^2 = 2 A^T A W$. For $A = \begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix}$ and $W = I_2$, $\nabla_W f = 2 A^T A = 2\begin{bmatrix} 1 & 1 \\ 1 & 2 \end{bmatrix} = \mathbf{\begin{bmatrix} 2 & 2 \\ 2 & 4 \end{bmatrix}}$.

---

## 6. Mid-Sem Synthesis & Common Pitfalls

- **Pitfall 1 — Forgetting the Transpose in $\nabla_X \text{tr}(GX)$:** $\text{tr}(M dX) = \text{tr}((M^T)^T dX)$, so the gradient is **$M^T$**, NOT $M$!
- **Pitfall 2 — Weeks 01–06 Mid-Sem Arc:** Subspaces & Rank $\to$ Projections & OLS $\to$ Spectral/PCA $\to$ SVD/Pseudoinverse $\to$ Multivariable Calculus $\to$ Matrix Calculus.

**Checklist:**
- [ ] Derive $\nabla_X \log\det X = X^{-T}$ and $d(X^{-1}) = -X^{-1}(dX)X^{-1}$.
- [ ] Use the Differential + Trace Trick to compute matrix gradients without index notation.
- [ ] Run [week06_matrix_calc_pytorch.py](week06_matrix_calc_pytorch.py) to verify matrix gradients against `torch.autograd`.
