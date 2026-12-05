# Chapters 9–10: Solved Numericals

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch09_10_boosting.py](ch09_10_boosting.py)

---

### Type 1: CART Gini Impurity & Information Gain
**Problem:** A node has $10$ samples ($6$ class A, $4$ class B). A split sends $(5\text{ A}, 1\text{ B})$ left and $(1\text{ A}, 3\text{ B})$ right. Compute parent Gini and weighted child Gini.

**Solution:**
- Parent Gini: $1 - (0.6^2 + 0.4^2) = 1 - (0.36 + 0.16) = 0.48$.
- Left Gini ($n_L = 6$): $1 - ((5/6)^2 + (1/6)^2) = 1 - \frac{26}{36} = \frac{10}{36} \approx 0.2778$.
- Right Gini ($n_R = 4$): $1 - ((1/4)^2 + (3/4)^2) = 1 - \frac{10}{16} = \frac{6}{16} = 0.3750$.
- Weighted Child Gini: $0.6(0.2778) + 0.4(0.3750) = 0.1667 + 0.1500 = 0.3167$ (reduction $= 0.1633$).

---

### Type 2: One Step of AdaBoost Weight Update
**Problem:** Equal weights $w_i = 0.2$ for $n = 5$ points. Stump $G_1$ misclassifies $1$ point ($\text{err}_1 = 0.2$). Compute $\alpha_1 = \frac{1}{2}\ln\frac{1 - \text{err}_1}{\text{err}_1}$ and the renormalized new weights.

**Solution:**
- $\alpha_1 = \frac{1}{2}\ln\frac{0.8}{0.2} = \frac{1}{2}\ln 4 = \ln 2 \approx 0.6931$.
- Unnormalized updates:
  - 4 correct points: $0.2 \cdot e^{-\ln 2} = 0.2 \cdot 0.5 = 0.1$ each (sum $= 0.4$).
  - 1 wrong point: $0.2 \cdot e^{+\ln 2} = 0.2 \cdot 2 = 0.4$.
- Total $= 0.4 + 0.4 = 0.8 \implies$ normalized weights: **$0.125$** each for the 4 correct points, **$0.50$** for the misclassified point! (Notice total weight on correct vs. wrong is now $50/50$!)
