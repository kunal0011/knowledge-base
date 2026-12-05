# Chapters 15–18: Solved Numericals

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch15_18_causal_dags.py](ch15_18_causal_dags.py)

---

### Type 1: Pearson $\chi^2$ Test on a $2 \times 2$ Contingency Table
**Problem:** Test independence between treatment and recovery ($\alpha = 0.05$, $\chi^2_{1, 0.95} = 3.841$):
- Drug: $30$ recovered, $10$ not ($R_1 = 40$).
- Placebo: $20$ recovered, $40$ not ($R_2 = 60$).
Total $N = 100$, $C_1 = 50$, $C_2 = 50$.

**Solution:**
Expected counts: $E_{11} = E_{12} = \frac{40 \times 50}{100} = 20$, $E_{21} = E_{22} = \frac{60 \times 50}{100} = 30$.

$$
\chi^2 = \frac{(30 - 20)^2}{20} + \frac{(10 - 20)^2}{20} + \frac{(20 - 30)^2}{30} + \frac{(40 - 30)^2}{30} = 5 + 5 + 3.333 + 3.333 = 16.667 > 3.841
$$

Reject $H_0$: recovery is strongly dependent on treatment!

---

### Type 2: Back-Door Adjustment for Confounded ATE
**Problem:** Suppose $50\%$ of patients are Mild ($Z=0$) and $50\%$ are Severe ($Z=1$). Observational data shows:
- $Z=0$: Drug ($T=1$) has $90\%$ recovery ($n=90$); Control ($T=0$) has $80\%$ recovery ($n=10$).
- $Z=1$: Drug ($T=1$) has $50\%$ recovery ($n=10$); Control ($T=0$) has $40\%$ recovery ($n=90$).
Compare the naive difference vs. the true causal $\text{ATE} = \mathbb{E}[Y(1) - Y(0)]$.

**Solution:**
- **Naive (Confounded!):** $\hat{P}(Y=1 \mid T=1) = \frac{81 + 5}{100} = 0.86$, $\hat{P}(Y=1 \mid T=0) = \frac{8 + 36}{100} = 0.44 \implies 0.86 - 0.44 = +0.42$ (massively inflated!).
- **Back-Door Adjustment:**
  - $\mathbb{E}[Y(1)] = 0.5(0.90) + 0.5(0.50) = 0.70$.
  - $\mathbb{E}[Y(0)] = 0.5(0.80) + 0.5(0.40) = 0.60$.
  - True causal $\text{ATE} = 0.70 - 0.60 = +0.10$ ($+10\%$)!
