# Chapter 4: Solved Numericals

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch04_classification.py](ch04_classification.py)

---

### Type 1: 1D & 2D LDA Decision Boundary
**Problem:** Two classes have $\pi_1 = \pi_2 = 0.5$, $\Sigma = I_2$, $\mu_1 = [0, 0]^\top$, and $\mu_2 = [2, 4]^\top$. Find the LDA decision boundary $\delta_2(x) = \delta_1(x)$.

**Solution:**
- $\delta_1(x) = 0 + \ln(0.5)$.
- $\delta_2(x) = x^\top \begin{bmatrix} 2 \\ 4 \end{bmatrix} - \frac{1}{2}(2^2 + 4^2) + \ln(0.5) = 2x_1 + 4x_2 - 10 + \ln(0.5)$.
- Equating $\delta_2(x) = \delta_1(x)$: $2x_1 + 4x_2 = 10 \iff x_1 + 2x_2 = 5$ (the perpendicular bisector passing through midpoint $(1, 2)$!).
