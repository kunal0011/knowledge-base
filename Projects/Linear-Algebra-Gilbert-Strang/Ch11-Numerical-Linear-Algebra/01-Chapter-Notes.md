# Chapter 11: Numerical Linear Algebra

> **Reference:** Gilbert Strang, *Introduction to Linear Algebra*, Ch. 11 (Sections 11.1–11.3)  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch11_numerical_la.py](ch11_numerical_la.py)

---

## 11.1 Gaussian Elimination in Practice: Partial Pivoting & Flops

### Why Textbook Elimination Fails on Real Computers
Computers store floating-point numbers with ~16 decimal digits (`float64`). If a pivot is tiny (like $10^{-16}$), dividing by it creates huge multipliers ($\sim 10^{16}$). When you add a huge number to a normal number, the normal number's lower digits **vanish completely** (**catastrophic cancellation**)!

- **The Fix — Partial Pivoting ($PA = LU$):** Before eliminating column $k$, look down column $k$ (rows $k \dots n$) and **swap the largest $|A_{ik}|$** into the pivot position! That guarantees every multiplier satisfies $|\ell_{ik}| \le 1$, keeping roundoff error tiny.
- **Operation Counts (Flops):**
  - Dense $LU$ factorization: $\approx \frac{1}{3} n^3$ flops (for $n = 10{,}000$, $\frac{1}{3} \times 10^{12}$!).
  - Triangular solve ($Lc = b, Ux = c$): $n^2$ flops.
  - **Banded matrices** (only $w$ diagonals around the main diagonal): $O(n w^2)$ flops — linear in $n$!

---

## 11.2 Norms and Condition Numbers ($\kappa(A)$)

### Beginner's Intuition: How Sensitive Is $Ax = b$ to Noise?
Suppose your measurements $b$ have a tiny $0.01\%$ sensor error $\Delta b$. Could the solution $x$ jump by $500\%$?
**Yes, if $A$'s columns are nearly parallel!** (Two nearly parallel lines intersect at a point that slides wildly if you nudge one line slightly.)

We measure this amplification using the **Matrix Norm** $\|A\| = \max_{x \neq 0} \frac{\|Ax\|}{\|x\|}$ (maximum stretch factor) and the **Condition Number**:

$$
\kappa(A) = \|A\| \|A^{-1}\| = \frac{\sigma_{\max}(A)}{\sigma_{\min}(A)} \ge 1
$$

- **The Error Bound:** $\frac{\|\Delta x\|}{\|x\|} \le \kappa(A) \frac{\|\Delta b\|}{\|b\|}$.
- **Rule of Thumb:** If $\kappa(A) \approx 10^k$, you can lose up to **$k$ digits of precision**!
- **Best possible matrix:** Orthogonal $Q$ has $\sigma_{\max} = \sigma_{\min} = 1 \implies \kappa_2(Q) = 1$ (zero error amplification!).

---

## 11.3 Iterative Methods: Jacobi, Gauss-Seidel, and Conjugate Gradient

### Why Iterate Instead of Using $A = LU$?
In 3D PDE simulations, $n$ can be $10^7$ with only ~7 nonzero entries per row. Even sparse $LU$ creates "fill-in" (zeros turning into nonzeros inside $L$ and $U$) and runs out of RAM!
**Iterative methods** never modify $A$ — they only multiply $A$ by vectors $x_k$ and improve the guess step by step.

Split $A = S - T$ and iterate $S x_{k+1} = T x_k + b$:
1. **Jacobi ($S = D$, diagonal):** Update every $x_i$ using *only* the previous step's values $x^{(k)}$. Easy to parallelize!
2. **Gauss-Seidel ($S = D + L$, lower triangle):** Use each newly computed $x_1^{(k+1)}, x_2^{(k+1)}, \dots$ **immediately** inside the same sweep! Usually converges twice as fast as Jacobi.
3. **When do they converge?** Error satisfies $e_{k+1} = (S^{-1}T) e_k$, so $e_k \to 0$ iff the **spectral radius** $\rho(S^{-1}T) = \max_i |\lambda_i(S^{-1}T)| < 1$.
4. **Conjugate Gradient (CG):** For symmetric positive definite $A \succ 0$, CG minimizes $\frac{1}{2}x^\top A x - b^\top x$ along $A$-orthogonal directions, converging in $O(\sqrt{\kappa})$ steps!
