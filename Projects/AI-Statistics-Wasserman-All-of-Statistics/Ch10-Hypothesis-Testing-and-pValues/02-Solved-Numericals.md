# Chapter 10: Solved Numericals

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch10_testing_fdr.py](ch10_testing_fdr.py)

---

### Type 1: Wald Test vs. Likelihood Ratio Test ($p$-value)
**Problem:** Coin flipped $n = 100$ times gives $X = 62$ heads. Test $H_0: p = 0.5$ vs $H_1: p \neq 0.5$ at $\alpha = 0.05$ using (a) Wald test and (b) LRT.

**Solution:**
- **(a) Wald:** $\hat{p} = 0.62$, $\widehat{\operatorname{se}} = \sqrt{\frac{0.62 \times 0.38}{100}} \approx 0.0485$.
  $W = \frac{0.62 - 0.50}{0.0485} \approx 2.472$ ($|W| > 1.96 \implies$ Reject $H_0$; $p$-value $\approx 0.0134$).
- **(b) LRT:**
  $\lambda = 2\left[ 62\ln\frac{0.62}{0.5} + 38\ln\frac{0.38}{0.5} \right] = 2[62(0.2151) + 38(-0.2744)] \approx 2(2.909) = 5.818 > \chi_{1, 0.95}^2 = 3.841 \implies$ Reject $H_0$!

---

### Type 2: Benjamini–Hochberg FDR Procedure
**Problem:** Five tests yield sorted $p$-values $[0.002, 0.015, 0.028, 0.045, 0.210]$ at $\alpha = 0.05$. Which hypotheses are rejected under (a) Bonferroni and (b) BH-FDR?

**Solution:**
- **(a) Bonferroni ($\alpha/5 = 0.01$):** Only $p_{(1)} = 0.002 \le 0.01$ is rejected ($1$ rejection).
- **(b) Benjamini–Hochberg ($p_{(k)} \le \frac{k}{5}(0.05) = 0.01 k$):**
  - $k=1$: $0.002 \le 0.01$ (yes)
  - $k=2$: $0.015 \le 0.02$ (yes)
  - $k=3$: $0.028 \le 0.03$ (yes)
  - $k=4$: $0.045 \le 0.04$ (no)
  - $k=5$: $0.210 \le 0.05$ (no)
  Largest $k$ is $3 \implies$ Reject $H_{0(1)}, H_{0(2)}, H_{0(3)}$!
