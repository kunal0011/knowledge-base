# Chapters 15–18: Solved Numericals

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch15_18_rf_highdim.py](ch15_18_rf_highdim.py)

---

### Type 1: Nearest Shrunken Centroids ($p \gg N$ Soft Thresholding)
**Problem:** Overall feature mean is $\bar{x}_j = 0$, class 1 mean ($n_1 = 25$) is $\bar{x}_{1j} = 1.2$, pooled within-class SD is $s_j = 2.0$, and class scaling factor $m_1 = \sqrt{\frac{1}{25} - \frac{1}{100}} = \sqrt{0.03} \approx 0.1732$. Compute $d_{1j} = \frac{\bar{x}_{1j} - \bar{x}_j}{m_1 s_j}$ and apply shrinkage threshold $\Delta = 2.0$.

**Solution:**
- $d_{1j} = \frac{1.2}{0.1732 \times 2.0} = \frac{1.2}{0.3464} \approx 3.464$.
- Soft-threshold by $\Delta = 2.0$: $d_{1j}' = \operatorname{sign}(3.464)\max(3.464 - 2.0, 0) = 1.464$.
- Shrunken centroid: $\bar{x}_{1j}' = 0 + 0.3464(1.464) \approx 0.507$ (features with $|d_{1j}| \le 2.0$ are shrunk to $0$, eliminating noise genes!).

---

### Type 2: Conditional Independence from Precision Matrix $\Theta = \Sigma^{-1}$
**Problem:** Given $\Theta = \Sigma^{-1} = \begin{bmatrix} 2 & -1 & 0 \\ -1 & 2 & -1 \\ 0 & -1 & 2 \end{bmatrix}$ for $(X_1, X_2, X_3)$, identify all conditional independences.

**Solution:**
Only $\Theta_{13} = \Theta_{31} = 0$, so $X_1 \perp X_3 \mid X_2$ (a Markov chain $X_1 - X_2 - X_3$!).
