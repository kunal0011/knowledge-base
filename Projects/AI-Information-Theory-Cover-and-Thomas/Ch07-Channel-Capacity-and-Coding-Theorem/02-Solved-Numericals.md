# Chapter 7: Solved Numericals

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch07_capacity.py](ch07_capacity.py)

---

### Type 1: BSC & BEC Capacity Calculation
**Problem:** Compute the capacity $C$ (in bits/use) of (a) $\text{BSC}(p = 0.11)$ and (b) $\text{BEC}(\alpha = 0.25)$.

**Solution:**
- **(a) $\text{BSC}(0.11)$:** $H_2(0.11) = -0.11\log_2(0.11) - 0.89\log_2(0.89) \approx 0.4999$ bits $\implies C = 1 - 0.4999 \approx 0.5001$ bits/use.
- **(b) $\text{BEC}(0.25)$:** $C = 1 - 0.25 = 0.75$ bits/use.

---

### Type 2: Symmetric Channel Capacity
**Problem:** Compute the capacity of a 3-symbol channel with transition matrix $P = \begin{bmatrix} 0.5 & 0.25 & 0.25 \\ 0.25 & 0.5 & 0.25 \\ 0.25 & 0.25 & 0.5 \end{bmatrix}$.

**Solution:**
Every row is a permutation of $[0.5, 0.25, 0.25]$ and every column sums to $1$ (**symmetric channel**), so uniform $p(x) = [1/3, 1/3, 1/3]$ maximizes $I(X; Y)$ and gives uniform $Y$ ($H(Y) = \log_2 3$):
- $H(\text{row}) = -0.5\log_2(0.5) - 2(0.25)\log_2(0.25) = 0.5 + 1.0 = 1.5$ bits.
- $C = \log_2 3 - 1.5 \approx 1.5850 - 1.5 = 0.0850$ bits/use.
