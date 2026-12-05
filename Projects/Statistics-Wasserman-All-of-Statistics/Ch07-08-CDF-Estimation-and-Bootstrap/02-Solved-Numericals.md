# Chapters 7–8: Solved Numericals

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch07_08_bootstrap.py](ch07_08_bootstrap.py)

---

### Type 1: DKW Simultaneous Confidence Band Width
**Problem:** You observe $n = 1{,}000$ data points. Compute the $95\%$ ($\alpha = 0.05$) DKW band half-width $\epsilon_n$. How many samples $n$ are needed for $\epsilon_n \le 0.02$?

**Solution:**
- For $n = 1{,}000, \alpha = 0.05$: $\epsilon_n = \sqrt{\frac{1}{2000} \ln\frac{2}{0.05}} = \sqrt{\frac{\ln 40}{2000}} = \sqrt{\frac{3.6889}{2000}} \approx 0.0429$.
- For $\epsilon_n \le 0.02$: $2 e^{-2n(0.02)^2} \le 0.05 \implies n \ge \frac{\ln 40}{2(0.0004)} = \frac{3.6889}{0.0008} \approx 4{,}612$.

---

### Type 2: Bootstrap Standard Error & Percentile vs. Pivotal CI
**Problem:** Given sample $\{2, 4, 5, 7, 12\}$ ($n = 5$, sample median $T_n = 5$). Suppose $B = 10$ bootstrap medians (sorted) are $[2, 4, 4, 4, 5, 5, 5, 7, 7, 12]$. Compute the bootstrap SE, $80\%$ Percentile CI, and $80\%$ Pivotal CI.

**Solution:**
- Mean of bootstrap medians $\bar{T}^* = 5.5$; sample SD gives $\widehat{\operatorname{se}}_{\text{boot}} \approx 2.68$.
- $10\%$ and $90\%$ quantiles of the 10 sorted replicates: $\theta^*_{0.1} \approx 3.8$, $\theta^*_{0.9} \approx 7.5$.
- **80% Percentile CI:** $[3.8, \; 7.5]$.
- **80% Pivotal CI:** $[2(5) - 7.5, \; 2(5) - 3.8] = [2.5, \; 6.2]$.
