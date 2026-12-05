# Chapter 11: Solved Numericals

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch11_interior_point.py](ch11_interior_point.py)

---

### Type 1: Central Path $x^*(t)$ & Duality Gap Bound $m / t$
**Problem:** Consider $\min_x x$ subject to $x \ge 2$ (i.e., $f_1(x) = 2 - x \le 0$, $m = 1$, $p^* = 2$). Find the exact central path $x^*(t)$, dual $\lambda^*(t)$, and duality gap $f_0(x^*(t)) - p^*$.

**Solution:**
Minimize $t x - \ln(x - 2)$ for $x > 2$:
- Derivative: $t - \frac{1}{x - 2} = 0 \implies x^*(t) = 2 + \frac{1}{t}$.
- Dual multiplier: $\lambda^*(t) = \frac{1}{-t f_1(x^*(t))} = \frac{1}{t(1/t)} = 1$.
- Duality gap: $f_0(x^*(t)) - p^* = \left(2 + \frac{1}{t}\right) - 2 = \frac{1}{t} = \frac{m}{t}$!

---

### Type 2: Barrier Method Iteration Count
**Problem:** An LP has $m = 100$ inequality constraints. Starting at $t^{(0)} = 1$ with $\mu = 10$, how many outer barrier iterations are needed to guarantee duality gap $\le 10^{-6}$?

**Solution:**
We need $\frac{m}{t^{(k)}} = \frac{100}{10^k} \le 10^{-6} \implies 10^k \ge 10^8 \implies k = 8$ outer iterations!
