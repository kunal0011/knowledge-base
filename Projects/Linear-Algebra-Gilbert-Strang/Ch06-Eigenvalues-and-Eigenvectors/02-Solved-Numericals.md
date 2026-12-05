# Chapter 6: Solved Numericals (All Problem Varieties)

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch06_eigenvalues.py](ch06_eigenvalues.py)

---

### Type 1: Eigenvalues, Eigenvectors, Diagonalization & $A^k$
**Problem:** Diagonalize $A = \begin{bmatrix} 3 & 1 \\ 0 & 2 \end{bmatrix}$ as $S \Lambda S^{-1}$ and compute $A^5$.

**Solution:**
1. $\det(A - \lambda I) = (3 - \lambda)(2 - \lambda) = 0 \implies \lambda_1 = 3, \lambda_2 = 2$. (Check: $3 + 2 = 5 = \operatorname{tr}(A)$, $3 \cdot 2 = 6 = \det(A)$.)
2. Eigenvectors:
   - $\lambda_1 = 3$: $(A - 3I)x = \begin{bmatrix} 0 & 1 \\ 0 & -1 \end{bmatrix} x = 0 \implies x_1 = \begin{bmatrix} 1 \\ 0 \end{bmatrix}$.
   - $\lambda_2 = 2$: $(A - 2I)x = \begin{bmatrix} 1 & 1 \\ 0 & 0 \end{bmatrix} x = 0 \implies x_2 = \begin{bmatrix} 1 \\ -1 \end{bmatrix}$.
3. $S = \begin{bmatrix} 1 & 1 \\ 0 & -1 \end{bmatrix}$, $S^{-1} = \begin{bmatrix} 1 & 1 \\ 0 & -1 \end{bmatrix}$, $\Lambda = \begin{bmatrix} 3 & 0 \\ 0 & 2 \end{bmatrix}$.
4. $A^5 = S \Lambda^5 S^{-1} = \begin{bmatrix} 1 & 1 \\ 0 & -1 \end{bmatrix} \begin{bmatrix} 243 & 0 \\ 0 & 32 \end{bmatrix} \begin{bmatrix} 1 & 1 \\ 0 & -1 \end{bmatrix} = \begin{bmatrix} 243 & 211 \\ 0 & 32 \end{bmatrix}$.

---

### Type 2: Fibonacci Numbers via Diagonalization
**Problem:** Express $F_k$ ($F_0 = 0, F_1 = 1, F_{k+2} = F_{k+1} + F_k$) using $u_k = A^k u_0$.

**Solution:**
$u_{k+1} = \begin{bmatrix} F_{k+2} \\ F_{k+1} \end{bmatrix} = \begin{bmatrix} 1 & 1 \\ 1 & 0 \end{bmatrix} \begin{bmatrix} F_{k+1} \\ F_k \end{bmatrix} = A u_k$ with $u_0 = \begin{bmatrix} 1 \\ 0 \end{bmatrix}$.
- Eigenvalues of $A$: $\lambda^2 - \lambda - 1 = 0 \implies \lambda_1 = \frac{1 + \sqrt{5}}{2}$, $\lambda_2 = \frac{1 - \sqrt{5}}{2}$.
- Eigenvectors: $x_1 = [\lambda_1, 1]^\top$, $x_2 = [\lambda_2, 1]^\top$.
- Decompose $u_0 = c_1 x_1 + c_2 x_2 \implies c_1 = \frac{1}{\sqrt{5}}, c_2 = -\frac{1}{\sqrt{5}}$.
- Second component gives Binet's formula: $F_k = \frac{\lambda_1^k - \lambda_2^k}{\sqrt{5}}$ (e.g., $F_6 = 8$).

---

### Type 3: Differential Equation $du/dt = Au$ & Matrix Exponential $e^{At}$
**Problem:** Solve $\frac{du}{dt} = \begin{bmatrix} -2 & 1 \\ 1 & -2 \end{bmatrix} u$ with $u(0) = \begin{bmatrix} 4 \\ 2 \end{bmatrix}$.

**Solution:**
1. Symmetric $A$ has $\lambda_1 = -1$ ($x_1 = [1, 1]^\top$) and $\lambda_2 = -3$ ($x_2 = [1, -1]^\top$).
2. Solve $u(0) = c_1 [1, 1]^\top + c_2 [1, -1]^\top = [4, 2]^\top \implies c_1 = 3, c_2 = 1$.
3. $u(t) = 3 e^{-t} \begin{bmatrix} 1 \\ 1 \end{bmatrix} + e^{-3t} \begin{bmatrix} 1 \\ -1 \end{bmatrix} = \begin{bmatrix} 3e^{-t} + e^{-3t} \\ 3e^{-t} - e^{-3t} \end{bmatrix}$. (Both $\lambda < 0 \implies u(t) \to 0$.)

---

### Type 4: Symmetric Spectral Decomposition $A = Q \Lambda Q^\top$
**Problem:** Factor $A = \begin{bmatrix} 1 & 2 \\ 2 & 1 \end{bmatrix}$ into $Q \Lambda Q^\top$.

**Solution:**
- Eigenvalues: $(1 - \lambda)^2 - 4 = 0 \implies \lambda_1 = 3, \lambda_2 = -1$.
- Unit orthogonal eigenvectors: $q_1 = \frac{1}{\sqrt{2}}[1, 1]^\top$, $q_2 = \frac{1}{\sqrt{2}}[1, -1]^\top$.
- $A = 3 q_1 q_1^\top - 1 q_2 q_2^\top = \frac{1}{2} \begin{bmatrix} 1 & 1 \\ 1 & -1 \end{bmatrix} \begin{bmatrix} 3 & 0 \\ 0 & -1 \end{bmatrix} \begin{bmatrix} 1 & 1 \\ 1 & -1 \end{bmatrix}$.

---

### Type 5: Positive Definiteness Tests
**Problem:** For which values of $c$ is $A = \begin{bmatrix} 2 & 4 & 0 \\ 4 & 10 & c \\ 0 & c & 5 \end{bmatrix}$ positive definite?

**Solution (Sylvester's Criterion — Leading Principal Determinants $> 0$):**
1. $\det(A_1) = 2 > 0$.
2. $\det(A_2) = 2(10) - 16 = 4 > 0$.
3. $\det(A_3) = 2(50 - c^2) - 4(20 - 0) = 100 - 2c^2 - 80 = 20 - 2c^2 > 0 \iff c^2 < 10 \iff |c| < \sqrt{10}$.
