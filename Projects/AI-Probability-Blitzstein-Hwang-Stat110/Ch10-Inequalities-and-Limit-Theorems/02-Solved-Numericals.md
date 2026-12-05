# Chapter 10: Solved Numericals (All Problem Varieties)

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch10_limits.py](ch10_limits.py)

---

### Type 1: Markov vs. Chebyshev vs. Chernoff Bounds
**Problem:** Let $X \sim \operatorname{Pois}(\lambda = 4)$. Bound $P(X \ge 8)$ using (a) Markov, (b) Chebyshev, and (c) Chernoff.

**Solution:**
- **(a) Markov:** $P(X \ge 8) \le \frac{4}{8} = 0.5$.
- **(b) Chebyshev:** $\mu = 4, \sigma^2 = 4 \implies P(X \ge 8) \le P(|X - 4| \ge 4) \le \frac{4}{4^2} = 0.25$.
- **(c) Chernoff:** $M_X(t) = e^{4(e^t - 1)}$. Minimize $e^{-8t + 4(e^t - 1)} \implies -8 + 4e^t = 0 \implies e^t = 2 \implies t = \ln 2$.
  Bound $= 2^{-8} e^{4(2 - 1)} = \frac{e^4}{256} \approx \frac{54.598}{256} \approx 0.2133$ (tightest!).

---

### Type 2: Central Limit Theorem Approximation (With Continuity Correction)
**Problem:** Roll a fair 6-sided die $n = 100$ times. Approximate $P(S_{100} \ge 380)$ where $S_{100} = \sum_{i=1}^{100} X_i$.

**Solution:**
For one die roll: $\mu = 3.5$, $\sigma^2 = \frac{35}{12} \approx 2.9167$.
For $S_{100}$: $\mathbb{E}[S_{100}] = 350$, $\operatorname{Var}(S_{100}) = 100 \cdot \frac{35}{12} = 291.67 \implies \operatorname{SD}(S_{100}) \approx 17.078$.
With continuity correction ($380 \to 379.5$):

$$
z = \frac{379.5 - 350}{17.078} \approx 1.727 \implies P(S_{100} \ge 380) \approx 1 - \Phi(1.727) \approx 0.0421 \; (4.21\%)
$$
