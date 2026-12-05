# Chapters 1–2: Solved Numericals

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch01_02_bandits.py](ch01_02_bandits.py)

---

### Type 1: UCB Action Selection
**Problem:** At step $t = 10$ ($\ln 10 \approx 2.3026$) with $c = 2$, two arms have:
- Arm 1: $Q(1) = 1.5, \; N(1) = 8$.
- Arm 2: $Q(2) = 1.0, \; N(2) = 2$.
Which arm does UCB pick?

**Solution:**
- $\text{UCB}(1) = 1.5 + 2\sqrt{\frac{2.3026}{8}} = 1.5 + 2(0.5365) = 2.573$.
- $\text{UCB}(2) = 1.0 + 2\sqrt{\frac{2.3026}{2}} = 1.0 + 2(1.0730) = 3.146$.
UCB picks **Arm 2** because its uncertainty bonus outweighs Arm 1's higher mean!
