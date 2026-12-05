# Chapters 1–4: Solved Numericals

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch01_04_inequalities.py](ch01_04_inequalities.py)

---

### Type 1: Sample Size Calculation via Chebyshev vs. Hoeffding
**Problem:** You flip a coin with unknown $p$ $n$ times and estimate $\hat{p}_n = \bar{X}_n$. How large must $n$ be so that $P(|\hat{p}_n - p| \ge 0.05) \le 0.02$ using (a) Chebyshev and (b) Hoeffding?

**Solution:**
- **(a) Chebyshev:** Since $p(1 - p) \le \frac{1}{4}$, $\operatorname{Var}(\hat{p}_n) \le \frac{1}{4n}$.
  Set $\frac{1/(4n)}{(0.05)^2} \le 0.02 \implies \frac{1}{4n \cdot 0.0025} = \frac{100}{n} \le 0.02 \implies n \ge 5{,}000$.
- **(b) Hoeffding ($X_i \in [0, 1]$):**
  Set $2 e^{-2 n (0.05)^2} \le 0.02 \implies e^{-0.005 n} \le 0.01 \implies 0.005 n \ge \ln(100) \approx 4.605 \implies n \ge \frac{4.605}{0.005} \approx 922$!
Hoeffding needs **$5.4\times$ fewer samples** than Chebyshev for the exact same guarantee!

---

### Type 2: Non-Identical Bounded RVs in Hoeffding
**Problem:** Let $X_1 \in [0, 1]$, $X_2 \in [0, 2]$, $X_3 \in [-1, 2]$ be independent. Bound $P(|\bar{X}_3 - \mathbb{E}[\bar{X}_3]| \ge 0.5)$.

**Solution:**
Widths $(b_i - a_i)$ are $1, 2, 3$, so $\sum (b_i - a_i)^2 = 1^2 + 2^2 + 3^2 = 14$.
By Hoeffding: $2 \exp\!\left(-\frac{2 \cdot 3^2 \cdot (0.5)^2}{14}\right) = 2 \exp\!\left(-\frac{4.5}{14}\right) = 2 e^{-0.3214} \approx 1.45$ (trivial $> 1$ for $n = 3$; becomes sharp as $n$ grows!).
