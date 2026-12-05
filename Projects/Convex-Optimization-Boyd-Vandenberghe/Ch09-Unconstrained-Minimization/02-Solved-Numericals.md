# Chapter 9: Solved Numericals

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch09_unconstrained.py](ch09_unconstrained.py)

---

### Type 1: Gradient Descent vs. Newton on an Ill-Conditioned Quadratic
**Problem:** Minimize $f(x_1, x_2) = \frac{1}{2}(x_1^2 + 100 x_2^2)$ from $x^{(0)} = [10, 1]^\top$. Compare (a) 1 exact-line-search GD step vs. (b) 1 Newton step.

**Solution:**
- $\nabla f(x) = [x_1, 100 x_2]^\top \implies \nabla f(x^{(0)}) = [10, 100]^\top$.
- $\nabla^2 f(x) = \begin{bmatrix} 1 & 0 \\ 0 & 100 \end{bmatrix}$ ($\kappa = 100$).
- **(a) Exact-line-search GD:** Minimize $f(10 - 10t, 1 - 100t) \implies t^* = \frac{10^2 + 100^2}{10^2 + 100 \cdot 100^2} = \frac{10100}{1000100} \approx 0.0101$.
  $x^{(1)}_{\text{GD}} \approx [9.899, -0.01]^\top$ (barely moved along $x_1$!).
- **(b) Newton Step:** $\Delta x_{\text{nt}} = -\begin{bmatrix} 1 & 0 \\ 0 & 1/100 \end{bmatrix} \begin{bmatrix} 10 \\ 100 \end{bmatrix} = \begin{bmatrix} -10 \\ -1 \end{bmatrix} \implies x^{(1)}_{\text{nt}} = [0, 0]^\top$ (**exact optimum in 1 step!**).

---

### Type 2: Newton's Method on Non-Quadratic $f(x) = e^x + e^{-2x}$
**Problem:** Take 1 Newton step from $x^{(0)} = 0$ on $f(x) = e^x + e^{-2x}$.

**Solution:**
- $f'(x) = e^x - 2e^{-2x} \implies f'(0) = 1 - 2 = -1$.
- $f''(x) = e^x + 4e^{-2x} \implies f''(0) = 1 + 4 = 5$.
- $x^{(1)} = 0 - \frac{-1}{5} = 0.2$ (exact min is $\frac{1}{3}\ln 2 \approx 0.2310$).
