# Chapter 7: Solved Numericals (All Problem Varieties)

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch07_svd.py](ch07_svd.py)

---

### Type 1: Full SVD of a $2 \times 2$ Symmetric & Non-Symmetric Matrix
**Problem:** Find $A = U \Sigma V^\top$ for $A = \begin{bmatrix} 3 & 0 \\ 4 & 5 \end{bmatrix}$? Better clean integer singular values: $A = \begin{bmatrix} 4 & 4 \\ -3 & 3 \end{bmatrix}$.

**Solution:**
1. $A^\top A = \begin{bmatrix} 4 & -3 \\ 4 & 3 \end{bmatrix} \begin{bmatrix} 4 & 4 \\ -3 & 3 \end{bmatrix} = \begin{bmatrix} 25 & 7 \\ 7 & 25 \end{bmatrix}$.
2. Eigenvalues of $A^\top A$: $(25 - \lambda)^2 - 49 = 0 \implies \lambda_1 = 32, \lambda_2 = 18$.
   - Singular values: $\sigma_1 = \sqrt{32} = 4\sqrt{2}$, $\sigma_2 = \sqrt{18} = 3\sqrt{2}$.
3. Eigenvectors of $A^\top A$:
   - $v_1 = \frac{1}{\sqrt{2}} \begin{bmatrix} 1 \\ 1 \end{bmatrix}$, $v_2 = \frac{1}{\sqrt{2}} \begin{bmatrix} 1 \\ -1 \end{bmatrix}$.
4. Left singular vectors $u_i = \frac{1}{\sigma_i} A v_i$:
   - $u_1 = \frac{1}{4\sqrt{2}} \frac{1}{\sqrt{2}} \begin{bmatrix} 8 \\ 0 \end{bmatrix} = \begin{bmatrix} 1 \\ 0 \end{bmatrix}$.
   - $u_2 = \frac{1}{3\sqrt{2}} \frac{1}{\sqrt{2}} \begin{bmatrix} 0 \\ -6 \end{bmatrix} = \begin{bmatrix} 0 \\ -1 \end{bmatrix}$.
5. Thus $U = \begin{bmatrix} 1 & 0 \\ 0 & -1 \end{bmatrix}$, $\Sigma = \begin{bmatrix} 4\sqrt{2} & 0 \\ 0 & 3\sqrt{2} \end{bmatrix}$, $V^\top = \frac{1}{\sqrt{2}} \begin{bmatrix} 1 & 1 \\ 1 & -1 \end{bmatrix}$.

---

### Type 2: Rectangular SVD & Four Subspaces Bases
**Problem:** Find the full SVD and bases for all 4 subspaces of $A = \begin{bmatrix} 2 & 2 \\ 1 & 1 \\ -2 & -2 \end{bmatrix}$ ($3 \times 2$, rank $1$).

**Solution:**
1. $A^\top A = \begin{bmatrix} 9 & 9 \\ 9 & 9 \end{bmatrix}$ has $\lambda_1 = 18 \implies \sigma_1 = 3\sqrt{2}$, $\lambda_2 = 0$.
2. $v_1 = \frac{1}{\sqrt{2}}[1, 1]^\top$ (basis for $C(A^\top)$), $v_2 = \frac{1}{\sqrt{2}}[1, -1]^\top$ (basis for $N(A)$).
3. $u_1 = \frac{1}{3\sqrt{2}} A v_1 = \frac{1}{3}[2, 1, -2]^\top$ (basis for $C(A)$).
4. Complete $N(A^\top) = u_1^\perp$: $u_2 = \frac{1}{\sqrt{5}}[1, -2, 0]^\top$, $u_3 = \frac{1}{3\sqrt{5}}[4, 2, 5]^\top$.

---

### Type 3: Rank-1 Compression & Eckart-Young Error
**Problem:** For $A = \begin{bmatrix} 4 & 4 \\ -3 & 3 \end{bmatrix}$ (Type 1), find the best rank-1 approximation $A_1$ and $\|A - A_1\|_2$, $\|A - A_1\|_F$.

**Solution:**
- $A_1 = \sigma_1 u_1 v_1^\top = (4\sqrt{2}) \begin{bmatrix} 1 \\ 0 \end{bmatrix} \frac{1}{\sqrt{2}} \begin{bmatrix} 1 & 1 \end{bmatrix} = \begin{bmatrix} 4 & 4 \\ 0 & 0 \end{bmatrix}$.
- $A - A_1 = \begin{bmatrix} 0 & 0 \\ -3 & 3 \end{bmatrix}$, so $\|A - A_1\|_2 = \sigma_2 = 3\sqrt{2}$ and $\|A - A_1\|_F = \sigma_2 = 3\sqrt{2}$.

---

### Type 4: Polar Decomposition $A = Q H$
**Problem:** Find the polar decomposition $A = Q H$ for $A = \begin{bmatrix} 4 & 4 \\ -3 & 3 \end{bmatrix}$.

**Solution:**
- $Q = U V^\top = \begin{bmatrix} 1 & 0 \\ 0 & -1 \end{bmatrix} \frac{1}{\sqrt{2}} \begin{bmatrix} 1 & 1 \\ 1 & -1 \end{bmatrix} = \frac{1}{\sqrt{2}} \begin{bmatrix} 1 & 1 \\ -1 & 1 \end{bmatrix}$ (orthogonal rotation!).
- $H = V \Sigma V^\top = \frac{1}{2} \begin{bmatrix} 1 & 1 \\ 1 & -1 \end{bmatrix} \begin{bmatrix} 4\sqrt{2} & 0 \\ 0 & 3\sqrt{2} \end{bmatrix} \begin{bmatrix} 1 & 1 \\ 1 & -1 \end{bmatrix} = \frac{\sqrt{2}}{2} \begin{bmatrix} 7 & 1 \\ 1 & 7 \end{bmatrix}$ (symmetric PD!).
