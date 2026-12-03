# Week 02: Norms, Inner Products, Orthogonal Projections, and Least Squares (OLS)

> **Course:** Mathematics for Machine Learning (IISc Bengaluru — Prof. A. P. Prathosh NPTEL Style)  
> **Prerequisites:** [Week 01: Vector Spaces & Subspaces](../Week-01-Vector-Spaces-and-Subspaces/01-Lecture-Notes.md)  
> **Companion Lab:** [week02_projections_pytorch.py](week02_projections_pytorch.py)

---

## 1. Intuition & Motivation (101 Story)

In Week 01, we saw that when you have 1,000 data points and 10 features ($A \in \mathbb{R}^{1000 \times 10}$), the system $A\mathbf{x} = \mathbf{b}$ is **overdetermined**—due to measurement noise, $\mathbf{b}$ almost never lies in the 10-dimensional column space $\mathcal{C}(A)$. There is **no exact solution**!

So what is the next best thing? Find $\hat{\mathbf{x}}$ such that $\hat{\mathbf{b}} = A\hat{\mathbf{x}}$ is the **closest point in $\mathcal{C}(A)$ to $\mathbf{b}$**!
What is the shortest distance from a point $\mathbf{b}$ floating in 3D space to a flat table ($\mathcal{C}(A)$)? Drop a **perpendicular** straight down! That perpendicular drop is the **Orthogonal Projection** $\hat{\mathbf{b}} = P\mathbf{b}$, and the error vector $\mathbf{e} = \mathbf{b} - A\hat{\mathbf{x}}$ is **orthogonal** to the entire column space $\mathcal{C}(A)$—giving us the **Normal Equations** $A^T A \hat{\mathbf{x}} = A^T \mathbf{b}$!

---

## 2. Key Idea & Geometric Interpretation

### 2.1 Vector Norms & Induced Matrix Norms
A norm $\|\cdot\| : V \to \mathbb{R}_{\ge 0}$ measures "length" (satisfying non-negativity, homogeneity $\|\alpha\mathbf{x}\| = |\alpha|\|\mathbf{x}\|$, and triangle inequality $\|\mathbf{x} + \mathbf{y}\| \le \|\mathbf{x}\| + \|\mathbf{y}\|$):
- **$\ell_p$ Vector Norm:** $\|\mathbf{x}\|_p = \left(\sum_{i=1}^n |x_i|^p\right)^{1/p}$ for $p \ge 1$; $\|\mathbf{x}\|_\infty = \max_i |x_i|$.
- **Cauchy-Schwarz Inequality:** $|\langle \mathbf{x}, \mathbf{y} \rangle| \le \|\mathbf{x}\|_2 \|\mathbf{y}\|_2$, defining angle $\cos\theta = \frac{\mathbf{x}^T\mathbf{y}}{\|\mathbf{x}\|_2 \|\mathbf{y}\|_2}$.
- **Frobenius Norm:** $\|A\|_F = \sqrt{\sum_{i,j} A_{ij}^2} = \sqrt{\text{tr}(A^T A)}$ (just the $\ell_2$ norm of $A$ flattened into a vector).
- **Spectral (Operator $\ell_2$) Norm:** $\|A\|_2 = \max_{\|\mathbf{x}\|_2 = 1} \|A\mathbf{x}\|_2 = \sigma_{\max}(A) = \sqrt{\lambda_{\max}(A^T A)}$.

### 2.2 Geometry of Orthogonal Projection & Normal Equations
- The residual $\mathbf{e} = \mathbf{b} - A\hat{\mathbf{x}}$ must be orthogonal to *every* column of $A$, which means $\mathbf{e} \in \mathcal{C}(A)^\perp = \mathcal{N}(A^T)$!
- Writing $A^T \mathbf{e} = \mathbf{0}$ gives $A^T(\mathbf{b} - A\hat{\mathbf{x}}) = \mathbf{0} \implies A^T A \hat{\mathbf{x}} = A^T \mathbf{b}$.
- The **Projection Matrix** onto $\mathcal{C}(A)$ (when $A$ has full column rank) is $P = A(A^T A)^{-1} A^T$. Notice $P$ is **symmetric** ($P^T = P$) and **idempotent** ($P^2 = P$ — projecting twice does nothing new!).

---

## 3. Mathematical Formulation & Complete Derivations

### 3.1 Derivation of Ordinary Least Squares (OLS) via Both Calculus & Geometry
**Goal:** Minimize $J(\mathbf{x}) = \frac{1}{2}\|A\mathbf{x} - \mathbf{b}\|_2^2$.
Expand the quadratic:

$$
J(\mathbf{x}) = \frac{1}{2}(A\mathbf{x} - \mathbf{b})^T(A\mathbf{x} - \mathbf{b}) = \frac{1}{2}\mathbf{x}^T A^T A \mathbf{x} - \mathbf{b}^T A \mathbf{x} + \frac{1}{2}\mathbf{b}^T \mathbf{b}
$$

Take the gradient with respect to $\mathbf{x}$ (using $\nabla_{\mathbf{x}}(\mathbf{x}^T S \mathbf{x}) = 2 S \mathbf{x}$ for symmetric $S = A^T A$, and $\nabla_{\mathbf{x}}(\mathbf{c}^T \mathbf{x}) = \mathbf{c}$):

$$
\nabla_{\mathbf{x}} J(\mathbf{x}) = A^T A \mathbf{x} - A^T \mathbf{b} = \mathbf{0} \implies A^T A \hat{\mathbf{x}} = A^T \mathbf{b}
$$

**When is $A^T A$ invertible?**
Let's prove: **$A^T A$ is invertible $\iff A$ has full column rank ($\mathcal{N}(A) = \{\mathbf{0}\}$).**
- ($\Rightarrow$) Suppose $A\mathbf{x} = \mathbf{0}$. Then $A^T A \mathbf{x} = \mathbf{0}$. If $A^T A$ is invertible, $\mathbf{x} = \mathbf{0}$.
- ($\Leftarrow$) Suppose $A^T A \mathbf{x} = \mathbf{0}$. Multiply on the left by $\mathbf{x}^T$:

$$
\mathbf{x}^T A^T A \mathbf{x} = \|A\mathbf{x}\|_2^2 = 0 \implies A\mathbf{x} = \mathbf{0}
$$

  Since $\mathcal{N}(A) = \{\mathbf{0}\}$, we must have $\mathbf{x} = \mathbf{0}$, so $\mathcal{N}(A^T A) = \{\mathbf{0}\}$ and $A^T A \in \mathbb{R}^{n \times n}$ is invertible!
Thus, when $A$ has full column rank:

$$
\hat{\mathbf{x}} = (A^T A)^{-1} A^T \mathbf{b}, \qquad \hat{\mathbf{b}} = A\hat{\mathbf{x}} = \underbrace{A(A^T A)^{-1} A^T}_{P} \mathbf{b}
$$

### 3.2 Ridge Regression ($L_2$-Regularized OLS)
When $A$ is rank-deficient or ill-conditioned, $(A^T A)^{-1}$ does not exist or blows up noise. Adding $\frac{\lambda}{2}\|\mathbf{x}\|_2^2$ ($\lambda > 0$):

$$
\nabla_{\mathbf{x}}\left(\frac{1}{2}\|A\mathbf{x} - \mathbf{b}\|_2^2 + \frac{\lambda}{2}\|\mathbf{x}\|_2^2\right) = (A^T A + \lambda I)\mathbf{x} - A^T \mathbf{b} = \mathbf{0} \implies \hat{\mathbf{x}}_{\text{ridge}} = (A^T A + \lambda I)^{-1} A^T \mathbf{b}
$$

Since $A^T A \succeq 0$ and $\lambda I \succ 0$, $(A^T A + \lambda I)$ has eigenvalues $\ge \lambda > 0$ and is **always** strictly positive definite and invertible!

### 3.3 Gram-Schmidt Orthonormalization & QR Factorization
Given linearly independent columns $\mathbf{a}_1, \dots, \mathbf{a}_n$, **Gram-Schmidt** constructs orthonormal vectors $\mathbf{q}_1, \dots, \mathbf{q}_n$ by iteratively subtracting projections onto previous $\mathbf{q}_j$:

$$
\mathbf{u}_k = \mathbf{a}_k - \sum_{j=1}^{k-1} (\mathbf{q}_j^T \mathbf{a}_k)\mathbf{q}_j, \qquad \mathbf{q}_k = \frac{\mathbf{u}_k}{\|\mathbf{u}_k\|_2}
$$

In matrix form, $A = Q R$ where $Q^T Q = I$ and $R$ is upper triangular ($R_{jk} = \mathbf{q}_j^T \mathbf{a}_k$). Plugging $A = QR$ into the Normal Equations gives $R^T Q^T Q R \hat{\mathbf{x}} = R^T Q^T \mathbf{b} \implies R\hat{\mathbf{x}} = Q^T \mathbf{b}$, avoiding squaring the condition number $\kappa(A^T A) = \kappa(A)^2$!

---

## 4. Research Context & Landmark References

| Reference | Authors / Year | Relevance to ML |
| :--- | :--- | :--- |
| **Matrix Computations** | Golub & Van Loan (2013) | Standard reference on QR vs. Normal Equations numerical stability ($\kappa(A)$ vs. $\kappa(A)^2$). |
| **Ridge Regression** | Hoerl & Kennard (1970) | Introduced $(A^T A + \lambda I)^{-1} A^T \mathbf{b}$ for ill-conditioned regression. |

---

## 5. Worked Numericals

### Numerical 1: Orthogonal Projection onto a Line & a Plane
Project $\mathbf{b} = [1, 2, 3]^T$ onto the line spanned by $\mathbf{a} = [1, 1, 0]^T$. Also find the orthogonal residual $\mathbf{e}$.

**Solution:**
1. $\hat{x} = \frac{\mathbf{a}^T \mathbf{b}}{\mathbf{a}^T \mathbf{a}} = \frac{1(1) + 1(2) + 0(3)}{1^2 + 1^2 + 0^2} = \frac{3}{2} = 1.5$.
2. Projection: $\hat{\mathbf{b}} = 1.5 \mathbf{a} = [1.5, 1.5, 0]^T$.
3. Residual: $\mathbf{e} = \mathbf{b} - \hat{\mathbf{b}} = [1 - 1.5,\; 2 - 1.5,\; 3 - 0]^T = [-0.5,\; 0.5,\; 3.0]^T$.
4. Check orthogonality: $\mathbf{a}^T \mathbf{e} = 1(-0.5) + 1(0.5) + 0(3) = 0$.

### Numerical 2: Fitting a Line $y = c + m t$ via Normal Equations
Fit $y = c + m t$ to $(t, y) \in \{(0, 1), (1, 2), (2, 2)\}$.

**Solution:**

$$
A = \begin{bmatrix} 1 & 0 \\ 1 & 1 \\ 1 & 2 \end{bmatrix}, \quad \mathbf{b} = \begin{bmatrix} 1 \\ 2 \\ 2 \end{bmatrix} \implies A^T A = \begin{bmatrix} 3 & 3 \\ 3 & 5 \end{bmatrix}, \quad A^T \mathbf{b} = \begin{bmatrix} 5 \\ 6 \end{bmatrix}
$$

Invert $A^T A$ ($\det = 15 - 9 = 6$):

$$
\hat{\mathbf{x}} = \frac{1}{6}\begin{bmatrix} 5 & -3 \\ -3 & 3 \end{bmatrix}\begin{bmatrix} 5 \\ 6 \end{bmatrix} = \frac{1}{6}\begin{bmatrix} 25 - 18 \\ -15 + 18 \end{bmatrix} = \begin{bmatrix} 7/6 \\ 1/2 \end{bmatrix}
$$

Best-fit line: $y = \frac{7}{6} + \frac{1}{2}t$.

---

### Numerical 3: Gram-Schmidt Orthonormalization of Two Vectors

Apply Gram-Schmidt to $\mathbf{a}_1 = [3, 4]^T$ and $\mathbf{a}_2 = [5, 0]^T$ to find orthonormal basis $\{\mathbf{q}_1, \mathbf{q}_2\}$ and $R$.

**Solution:**
1. $\|\mathbf{a}_1\|_2 = 5 \implies \mathbf{q}_1 = [0.6, 0.8]^T$, $R_{11} = 5$.
2. $R_{12} = \mathbf{q}_1^T \mathbf{a}_2 = 0.6(5) + 0.8(0) = 3$.
3. $\mathbf{u}_2 = \mathbf{a}_2 - 3\mathbf{q}_1 = [5, 0]^T - [1.8, 2.4]^T = [3.2, -2.4]^T$.
4. $\|\mathbf{u}_2\|_2 = \sqrt{3.2^2 + (-2.4)^2} = \sqrt{10.24 + 5.76} = 4 \implies \mathbf{q}_2 = [0.8, -0.6]^T$, $R_{22} = 4$.

### Numerical 4: Ridge Regression Solution on Collinear Columns

Let $A = \begin{bmatrix} 1 & 1 \\ 1 & 1 \end{bmatrix}$ (rank 1, singular $A^T A$!), $\mathbf{b} = [2, 2]^T$, and Ridge penalty $\lambda = 2$. Compute $\hat{\mathbf{x}}_{\text{ridge}} = (A^T A + \lambda I)^{-1} A^T \mathbf{b}$.

**Solution:**
$A^T A + 2I = \begin{bmatrix} 2 & 2 \\ 2 & 2 \end{bmatrix} + \begin{bmatrix} 2 & 0 \\ 0 & 2 \end{bmatrix} = \begin{bmatrix} 4 & 2 \\ 2 & 4 \end{bmatrix}$, $\det = 12$, $A^T \mathbf{b} = \begin{bmatrix} 4 \\ 4 \end{bmatrix}$.

$$
\hat{\mathbf{x}}_{\text{ridge}} = \frac{1}{12}\begin{bmatrix} 4 & -2 \\ -2 & 4 \end{bmatrix}\begin{bmatrix} 4 \\ 4 \end{bmatrix} = \frac{1}{12}\begin{bmatrix} 8 \\ 8 \end{bmatrix} = \begin{bmatrix} 2/3 \\ 2/3 \end{bmatrix}
$$

---

## 6. Common Pitfalls & Summary Checklist

- **Pitfall 1 — Squaring the Condition Number:** Forming $A^T A$ squares the condition number ($\kappa(A^T A) = \kappa(A)^2$), losing twice as many digits of floating-point precision. Production solvers (`torch.linalg.lstsq`) use **QR** or **SVD**, never `(A.T @ A).inv()`.
- **Pitfall 2 — Projection Matrix Properties:** Always check $P^2 = P$ and $P^T = P$ for orthogonal projections; its eigenvalues can only be $0$ or $1$, and $\text{tr}(P) = \text{rank}(P)$.

**Checklist:**
- [ ] Derive Normal Equations $A^T A \hat{\mathbf{x}} = A^T \mathbf{b}$ both geometrically and via calculus.
- [ ] Prove $A^T A$ is invertible iff $A$ has full column rank.
- [ ] Run [week02_projections_pytorch.py](week02_projections_pytorch.py) to verify Gram-Schmidt, QR, and OLS projections.
