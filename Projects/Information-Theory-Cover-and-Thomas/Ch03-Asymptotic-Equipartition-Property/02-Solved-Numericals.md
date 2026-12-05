# Chapter 3: Solved Numericals

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch03_aep.py](ch03_aep.py)

---

### Type 1: Typical Set Size vs. Total Sequence Space
**Problem:** A binary source has $p(1) = 0.1, p(0) = 0.9$ and emits $n = 100$ symbols. Compare the total number of binary sequences $2^{100}$ against the typical set size $\approx 2^{n H_2(0.1)}$.

**Solution:**
- $H_2(0.1) = -0.1 \log_2(0.1) - 0.9 \log_2(0.9) \approx 0.3322 + 0.1368 = 0.4690$ bits/symbol.
- Typical set size: $2^{100 \times 0.4690} = 2^{46.9} \approx 1.32 \times 10^{14}$.
- Total sequences: $2^{100} \approx 1.27 \times 10^{30}$.
The typical set is a tiny fraction ($10^{-16}$) of all sequences, yet holds almost $100\%$ of the probability!

---

### Type 2: Probability of a Typical Sequence
**Problem:** For $p(1) = 0.25, p(0) = 0.75$ and $n = 100$, what is the probability of a typical sequence (with $25$ ones and $75$ zeros)?

**Solution:**
$H_2(0.25) = -0.25(-2) - 0.75(\log_2 3 - 2) = 2 - 0.75(1.5850) = 0.8113$ bits.
$p(x^n) = (0.25)^{25}(0.75)^{75} = 2^{-100 H_2(0.25)} = 2^{-81.13}$.
