# Chapters 11–12: Solved Numericals

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch11_12_sanov_maxent.py](ch11_12_sanov_maxent.py)

---

### Type 1: Sanov's Theorem (Large Deviation Exponent of a Fair Coin)
**Problem:** Flip a fair coin $Q = (0.5, 0.5)$ $n = 100$ times. Use Sanov's Theorem to approximate $P(\text{at least } 70 \text{ Heads})$.

**Solution:**
The set $E = \{P : P(1) \ge 0.70\}$ has closest distribution to $Q = (0.5, 0.5)$ at the boundary $P^* = (0.7, 0.3)$.
- $D(P^* \| Q) = 0.7 \log_2\frac{0.7}{0.5} + 0.3 \log_2\frac{0.3}{0.5} = 1 - H_2(0.7) \approx 1 - 0.8813 = 0.1187$ bits.
- Sanov's exponent: $P(\hat{p} \ge 0.7) \approx 2^{-100 \times 0.1187} = 2^{-11.87} \approx 2.67 \times 10^{-4}$.

---

### Type 2: MaxEnt = Minimum KL from Uniform (Boltzmann Distribution)
**Problem:** Find the distribution $p = (p_1, p_2, p_3)$ on energies $E = (0, 1, 2)$ maximizing $H(p)$ subject to $\mathbb{E}[E] = 0.5$.

**Solution:**
$p_i^* = \frac{e^{-\beta E_i}}{Z(\beta)}$. Let $r = e^{-\beta}$, so $p^* = \frac{(1, r, r^2)}{1 + r + r^2}$.
Constraint $\mathbb{E}[E] = \frac{r + 2r^2}{1 + r + r^2} = 0.5 \implies 2r + 4r^2 = 1 + r + r^2 \implies 3r^2 + r - 1 = 0$.
Positive root: $r = \frac{-1 + \sqrt{13}}{6} \approx 0.4343$, giving $p^* \approx [0.616, \, 0.268, \, 0.116]$.
