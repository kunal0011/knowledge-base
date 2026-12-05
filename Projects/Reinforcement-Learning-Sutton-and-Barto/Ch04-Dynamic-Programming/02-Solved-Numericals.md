# Chapter 4: Solved Numericals

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch04_dp.py](ch04_dp.py)

---

### Type 1: Value Iteration Sweeps on a 2-State MDP
**Problem:** States $s_1, s_2$ ($\gamma = 0.9$). From $s_1$: Action $a$ gives reward $+1$, stays at $s_1$; Action $b$ gives reward $0$, moves to $s_2$. From $s_2$: any action gives $+3$ and goes to $s_1$. Starting from $V_0 = [0, 0]^\top$, compute $V_1$ and $V_2$, plus exact $v_*$.

**Solution:**
- $V_1(s_1) = \max(1 + 0.9(0), \; 0 + 0.9(0)) = 1.0$; $V_1(s_2) = 3 + 0.9(0) = 3.0$.
- $V_2(s_1) = \max(1 + 0.9(1.0), \; 0 + 0.9(3.0)) = \max(1.9, \; 2.7) = 2.7$ (action $b$ wins!); $V_2(s_2) = 3 + 0.9(1.0) = 3.9$.
- Exact $v_*$ (action $b$ at $s_1$): $v_*(s_1) = 0.9 v_*(s_2)$, $v_*(s_2) = 3 + 0.9 v_*(s_1) \implies v_*(s_2) = \frac{3}{1 - 0.81} = \frac{3}{0.19} \approx 15.789$, $v_*(s_1) \approx 14.211$.
