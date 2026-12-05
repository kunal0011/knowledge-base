# Chapter 9: Solved Numericals (All Problem Varieties)

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch09_complex_fft.py](ch09_complex_fft.py)

---

### Type 1: Complex Inner Product, Norm & Orthogonality
**Problem:** Given $u = [1, i, 1 - i]^\top$ and $v = [2i, 1, 1 + i]^\top$, compute $\|u\|$, $u^H v$, and $v^H u$.

**Solution:**
- $\|u\|^2 = |1|^2 + |i|^2 + |1 - i|^2 = 1 + 1 + (1 + 1) = 4 \implies \|u\| = 2$.
- $u^H v = \bar{1}(2i) + \overline{i}(1) + \overline{(1 - i)}(1 + i) = 2i - i + (1 + i)(1 + i) = i + 2i = 3i$.
- $v^H u = \overline{u^H v} = -3i$.

---

### Type 2: Hermitian Spectral Decomposition $A = Q \Lambda Q^H$
**Problem:** Find real eigenvalues and orthonormal eigenvectors of $A = \begin{bmatrix} 2 & 1 - i \\ 1 + i & 3 \end{bmatrix}$.

**Solution:**
1. $A^H = A$ (Hermitian!). $\operatorname{tr}(A) = 5$, $\det(A) = 6 - (1 - i)(1 + i) = 6 - 2 = 4$.
2. $\lambda^2 - 5\lambda + 4 = 0 \implies \lambda_1 = 4, \lambda_2 = 1$ (both real!).
3. Eigenvectors:
   - $\lambda_1 = 4$: $(A - 4I)x = \begin{bmatrix} -2 & 1 - i \\ 1 + i & -1 \end{bmatrix} x = 0 \implies x_1 = \begin{bmatrix} 1 - i \\ 2 \end{bmatrix}$, $\|x_1\| = \sqrt{2 + 4} = \sqrt{6} \implies q_1 = \frac{1}{\sqrt{6}} \begin{bmatrix} 1 - i \\ 2 \end{bmatrix}$.
   - $\lambda_2 = 1$: $(A - I)x = \begin{bmatrix} 1 & 1 - i \\ 1 + i & 2 \end{bmatrix} x = 0 \implies x_2 = \begin{bmatrix} -(1 - i) \\ 1 \end{bmatrix} = \begin{bmatrix} -1 + i \\ 1 \end{bmatrix}$, $\|x_2\| = \sqrt{3} \implies q_2 = \frac{1}{\sqrt{3}} \begin{bmatrix} -1 + i \\ 1 \end{bmatrix}$.
4. Check orthogonality: $q_1^H q_2 = \frac{1}{\sqrt{18}}\big((1+i)(-1+i) + 2(1)\big) = \frac{1}{\sqrt{18}}(-2 + 2) = 0$.

---

### Type 3: 4-Point DFT ($F_4 x$) and Cooley-Tukey Butterfly Step
**Problem:** Compute $y = F_4 x$ for $x = [1, 2, 3, 4]^\top$ using the $2$-point FFT butterfly factorization.

**Solution:**
1. Split into even $x_{\text{even}} = [x_0, x_2]^\top = [1, 3]^\top$ and odd $x_{\text{odd}} = [x_1, x_3]^\top = [2, 4]^\top$.
2. Apply $F_2 = \begin{bmatrix} 1 & 1 \\ 1 & -1 \end{bmatrix}$:
   - $y_{\text{even}} = F_2 [1, 3]^\top = [4, -2]^\top$.
   - $y_{\text{odd}} = F_2 [2, 4]^\top = [6, -2]^\top$.
3. Multiply $y_{\text{odd}}$ by $D_2 = \operatorname{diag}(1, i)$: $D_2 y_{\text{odd}} = [6, -2i]^\top$.
4. Combine:
   - Top half: $y_{\text{even}} + D_2 y_{\text{odd}} = [4 + 6, \; -2 - 2i]^\top = [10, \; -2 - 2i]^\top$.
   - Bottom half: $y_{\text{even}} - D_2 y_{\text{odd}} = [4 - 6, \; -2 + 2i]^\top = [-2, \; -2 + 2i]^\top$.
**Answer:** $F_4 x = [10, -2 - 2i, -2, -2 + 2i]^\top$. (Inverse: $x = \frac{1}{4} F_4^H y$.)
