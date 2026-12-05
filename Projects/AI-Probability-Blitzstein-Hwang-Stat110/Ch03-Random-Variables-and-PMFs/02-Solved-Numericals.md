# Chapter 3: Solved Numericals (All Problem Varieties)

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch03_discrete_rvs.py](ch03_discrete_rvs.py)

---

### Type 1: PMF Normalization & CDF Jumps
**Problem:** A discrete RV $X \in \{1, 2, 3, 4\}$ has PMF $P(X = k) = c k$. Find $c$, $P(X \ge 3)$, and write $F_X(2.5)$.

**Solution:**
- Normalization: $c(1 + 2 + 3 + 4) = 10c = 1 \implies c = \frac{1}{10}$.
- $P(X \ge 3) = \frac{3 + 4}{10} = 0.7$.
- $F_X(2.5) = P(X \le 2.5) = P(X = 1) + P(X = 2) = 0.1 + 0.2 = 0.3$.

---

### Type 2: Binomial vs. Hypergeometric (With vs. Without Replacement)
**Problem:** An urn has $6$ white and $4$ black balls. Draw $n = 3$ balls. Find $P(X = 2 \text{ white})$ (a) **with** replacement and (b) **without** replacement.

**Solution:**
- **(a) With replacement:** $X \sim \operatorname{Bin}(3, 0.6)$:

$$
P(X = 2) = \binom{3}{2} (0.6)^2 (0.4)^1 = 3 \times 0.36 \times 0.4 = 0.432
$$

- **(b) Without replacement:** $X \sim \operatorname{HGeom}(6, 4, 3)$:

$$
P(X = 2) = \frac{\binom{6}{2}\binom{4}{1}}{\binom{10}{3}} = \frac{15 \times 4}{120} = \frac{60}{120} = 0.5
$$

---

### Type 3: Transforming a Discrete RV ($Y = (X - 1)^2$)
**Problem:** Let $X \sim \operatorname{Bin}(3, 1/2)$ ($P(X=0,1,2,3) = 1/8, 3/8, 3/8, 1/8$). Find the PMF of $Y = (X - 1)^2$.

**Solution:**
Map each $x \mapsto (x - 1)^2$:
- $x = 1 \mapsto y = 0$: $P(Y = 0) = P(X = 1) = 3/8$.
- $x = 0 \text{ or } 2 \mapsto y = 1$: $P(Y = 1) = P(X = 0) + P(X = 2) = 1/8 + 3/8 = 4/8 = 1/2$.
- $x = 3 \mapsto y = 4$: $P(Y = 4) = P(X = 3) = 1/8$.
(Check: $3/8 + 4/8 + 1/8 = 1$.)
