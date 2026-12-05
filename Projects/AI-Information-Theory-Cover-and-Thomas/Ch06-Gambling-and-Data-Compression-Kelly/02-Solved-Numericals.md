# Chapter 6: Solved Numericals

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch06_kelly.py](ch06_kelly.py)

---

### Type 1: Optimal Kelly Doubling Rate
**Problem:** A 2-horse race has true probabilities $p = [3/4, 1/4]$ and fair odds $o = [2, 2]$. Find the optimal Kelly bet $b^*$, doubling rate $W^*(p)$, and wealth factor after $n = 20$ races.

**Solution:**
- Optimal bet: $b^* = p = [0.75, 0.25]$.
- Entropy: $H_2(0.75) \approx 0.8113$ bits.
- Doubling rate: $W^*(p) = \log_2(2) - H_2(0.75) = 1 - 0.8113 = 0.1887$ bits/race.
- Expected exponential wealth after $20$ races: $2^{20 \times 0.1887} = 2^{3.774} \approx 13.68\times$ initial wealth!
