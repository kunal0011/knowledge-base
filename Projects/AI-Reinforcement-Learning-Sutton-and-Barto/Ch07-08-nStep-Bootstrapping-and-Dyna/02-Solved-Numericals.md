# Chapters 7–8: Solved Numericals

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch07_08_dyna.py](ch07_08_dyna.py)

---

### Type 1: 1-Step vs. 3-Step Return Target
**Problem:** Along trajectory $S_0 \xrightarrow{R_1=2} S_1 \xrightarrow{R_2=0} S_2 \xrightarrow{R_3=4} S_3$ with $\gamma = 0.5$ and $V(S_1) = 10, V(S_3) = 8$, compute $G_{0:1}$ and $G_{0:3}$.

**Solution:**
- $G_{0:1} = R_1 + \gamma V(S_1) = 2 + 0.5(10) = 7.0$.
- $G_{0:3} = R_1 + \gamma R_2 + \gamma^2 R_3 + \gamma^3 V(S_3) = 2 + 0.5(0) + 0.25(4) + 0.125(8) = 2 + 0 + 1 + 1 = 4.0$.
