# Chapters 9–10: Solved Numericals

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch09_10_awgn_rd.py](ch09_10_awgn_rd.py)

---

### Type 1: Water-Filling Over Parallel Gaussian Channels
**Problem:** Three parallel Gaussian channels have noise variances $N = [1, 2, 5]$ and total power budget $P = 4$. Find the optimal water-filling powers $P_1^*, P_2^*, P_3^*$ and total capacity $C$.

**Solution:**
1. Try all 3 active: $(\nu - 1) + (\nu - 2) + (\nu - 5) = 4 \implies 3\nu = 12 \implies \nu = 4$.
   Check $P_3^* = 4 - 5 = -1 < 0$ (invalid! Channel 3 is too noisy).
2. Drop channel 3 ($P_3^* = 0$), solve on channels 1 and 2:
   $(\nu - 1) + (\nu - 2) = 4 \implies 2\nu = 7 \implies \nu = 3.5$.
   - $P_1^* = 3.5 - 1 = 2.5$, $P_2^* = 3.5 - 2 = 1.5$, $P_3^* = 0$.
3. Total capacity: $C = \frac{1}{2}\log_2(1 + \frac{2.5}{1}) + \frac{1}{2}\log_2(1 + \frac{1.5}{2}) = \frac{1}{2}\log_2(3.5) + \frac{1}{2}\log_2(1.75) \approx 0.9037 + 0.4037 = 1.3074$ bits/use.

---

### Type 2: Gaussian Rate-Distortion
**Problem:** Compress $X \sim \mathcal{N}(0, 16)$ ($\sigma^2 = 16$) at distortion $D = 1$. How many bits/sample are required?

**Solution:**
$R(1) = \frac{1}{2}\log_2\frac{16}{1} = \frac{1}{2}(4) = 2$ bits/sample.
