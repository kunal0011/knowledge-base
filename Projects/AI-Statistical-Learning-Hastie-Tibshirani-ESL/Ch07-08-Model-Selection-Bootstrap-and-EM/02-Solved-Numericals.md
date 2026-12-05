# Chapters 7–8: Solved Numericals

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch07_08_selection_em.py](ch07_08_selection_em.py)

---

### Type 1: Bagging Variance Reduction Formula
**Problem:** A single deep decision tree has variance $\sigma^2 = 10$ and pairwise correlation between bootstrap trees $\rho = 0.4$. Compute the ensemble variance for $B = 10$ and $B \to \infty$ trees.

**Solution:**
- $B = 10$: $0.4(10) + \frac{1 - 0.4}{10}(10) = 4.0 + 0.6 = 4.6$.
- $B \to \infty$: $\rho \sigma^2 = 4.0$.

---

### Type 2: Mallows $C_p$ Model Comparison
**Problem:** Given $N = 100$, $\hat{\sigma}_\epsilon^2 = 2.0$. Model A ($d = 5$ params) has training MSE $1.80$; Model B ($d = 20$ params) has training MSE $1.35$. Which has lower $C_p$?

**Solution:**
- $C_p(A) = 1.80 + \frac{2(5)}{100}(2.0) = 1.80 + 0.20 = 2.00$.
- $C_p(B) = 1.35 + \frac{2(20)}{100}(2.0) = 1.35 + 0.80 = 2.15$.
Model A wins ($2.00 < 2.15$) despite higher training MSE!
