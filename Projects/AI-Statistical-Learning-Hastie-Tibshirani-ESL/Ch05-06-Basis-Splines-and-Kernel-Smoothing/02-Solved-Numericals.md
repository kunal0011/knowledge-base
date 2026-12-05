# Chapters 5–6: Solved Numericals

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch05_06_smoothing.py](ch05_06_smoothing.py)

---

### Type 1: Truncated Power Basis Evaluation
**Problem:** Evaluate the cubic spline $f(x) = 1 + 2x - x^2 + 0.5 x^3 + 3(x - 2)_+^3$ at $x = 1$ and $x = 4$.

**Solution:**
- At $x = 1 < 2$: $(1 - 2)_+^3 = 0$, so $f(1) = 1 + 2 - 1 + 0.5 = 2.5$.
- At $x = 4 > 2$: $(4 - 2)_+^3 = 2^3 = 8$, so $f(4) = 1 + 8 - 16 + 32 + 3(8) = 25 + 24 = 49$.

---

### Type 2: Local Linear Regression vs. Nadaraya–Watson at Boundary
**Problem:** Given $(0, 0), (1, 1), (2, 2)$ ($y = x$ exact!), predict at boundary $x_0 = 0$ with weights $w = [1.0, 0.6, 0.1]$ under (a) Nadaraya–Watson and (b) Local Linear Regression.

**Solution:**
- **(a) Nadaraya–Watson:** $\frac{1.0(0) + 0.6(1) + 0.1(2)}{1.0 + 0.6 + 0.1} = \frac{0.8}{1.7} \approx 0.4706$ (**biased upward** by $0.47$!).
- **(b) Local Linear:** Fits $\hat{y} = x$ exactly, so $\hat{f}(0) = 0.0$ (**zero boundary bias**!).
