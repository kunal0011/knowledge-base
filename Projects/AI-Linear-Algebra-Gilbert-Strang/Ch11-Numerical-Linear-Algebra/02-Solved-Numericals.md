# Chapter 11: Solved Numericals (All Problem Varieties)

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch11_numerical_la.py](ch11_numerical_la.py)

---

### Type 1: Why Partial Pivoting Matters (Small Pivot Catastrophe)
**Problem:** Solve $\begin{bmatrix} 10^{-4} & 1 \\ 1 & 1 \end{bmatrix} \begin{bmatrix} x_1 \\ x_2 \end{bmatrix} = \begin{bmatrix} 1 \\ 2 \end{bmatrix}$ in 3-digit rounded arithmetic **without** vs. **with** partial pivoting.

**Solution:**
- **Exact solution:** $x_1 = \frac{1}{1 - 10^{-4}} \approx 1.0001$, $x_2 \approx 0.9999$.
- **Without pivoting (3-digit rounding):**
  - $\ell_{21} = 1 / 10^{-4} = 10^4$.
  - $R_2 \leftarrow [0, \; 1 - 10^4 \mid 2 - 10^4] \xrightarrow{\text{3-digit round}} [0, -10^4 \mid -10^4] \implies x_2 = 1.00$.
  - Back-sub: $10^{-4} x_1 + 1.00 = 1.00 \implies x_1 = 0.00$ (**100% error**!).
- **With partial pivoting (swap $R_1 \leftrightarrow R_2$):**
  - $\ell_{21} = 10^{-4}$, $R_2 \leftarrow [0, 1 - 10^{-4} \mid 1 - 2\cdot 10^{-4}] \xrightarrow{\text{3-digit}} x_2 = 1.00$, then $x_1 + 1.00 = 2.00 \implies x_1 = 1.00$ (**accurate**!).

---

### Type 2: Matrix Norms & Condition Number $\kappa(A)$
**Problem:** Compute $\|A\|_1$, $\|A\|_\infty$, $\|A\|_2$, and $\kappa_2(A)$ for $A = \begin{bmatrix} 3 & 0 \\ 0 & 0.01 \end{bmatrix}$ and $B = \begin{bmatrix} 1 & 1 \\ 1 & 1.001 \end{bmatrix}$.

**Solution:**
- For $A$: $\|A\|_1 = \|A\|_\infty = \|A\|_2 = 3$, $\sigma_{\min}(A) = 0.01$, so $\kappa_2(A) = \frac{3}{0.01} = 300$.
- For $B$: $\|B\|_1 = \|B\|_\infty = 2.001$. $\det(B) = 0.001$, $\operatorname{tr}(B) = 2.001$, so $\lambda_1 \approx 2.0005, \lambda_2 \approx 0.0005$, giving $\kappa_2(B) \approx \frac{2.0005}{0.0005} \approx 4001$ (ill-conditioned!).

---

### Type 3: Jacobi vs. Gauss-Seidel Iteration & Spectral Radius
**Problem:** Perform 2 iterations starting from $x_0 = [0, 0]^\top$ for $A x = b$ where $A = \begin{bmatrix} 4 & -1 \\ -1 & 4 \end{bmatrix}$, $b = \begin{bmatrix} 3 \\ 3 \end{bmatrix}$ (exact $x^* = [1, 1]^\top$), and find the spectral radii $\rho(B_J)$ and $\rho(B_{GS})$.

**Solution:**
- **Jacobi:** $x_{k+1} = \frac{1}{4}(b - (L+U)x_k) \implies x_1 = [0.75, 0.75]^\top$, $x_2 = [0.9375, 0.9375]^\top$.
  - Iteration matrix $B_J = D^{-1}(-(L+U)) = \begin{bmatrix} 0 & 1/4 \\ 1/4 & 0 \end{bmatrix}$ has $\rho(B_J) = \frac{1}{4} = 0.25$.
- **Gauss-Seidel:**
  - $k=1$: $x_1^{(1)} = \frac{3 + 0}{4} = 0.75$; $x_2^{(1)} = \frac{3 + 0.75}{4} = 0.9375$.
  - $k=2$: $x_1^{(2)} = \frac{3 + 0.9375}{4} = 0.984375$; $x_2^{(2)} = \frac{3 + 0.984375}{4} = 0.99609375$.
  - Iteration matrix $B_{GS} = -(D+L)^{-1} U = \begin{bmatrix} 0 & 1/4 \\ 0 & 1/16 \end{bmatrix}$ has $\rho(B_{GS}) = \frac{1}{16} = \rho(B_J)^2$!
