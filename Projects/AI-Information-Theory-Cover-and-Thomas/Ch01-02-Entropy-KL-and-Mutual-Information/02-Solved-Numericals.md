# Chapters 1–2: Solved Numericals

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch01_02_entropy_kl.py](ch01_02_entropy_kl.py)

---

### Type 1: Entropy, Joint Entropy, Conditional Entropy & Mutual Information
**Problem:** Joint distribution $p(x, y)$ over $\{0, 1\} \times \{0, 1\}$:
$p(0, 0) = \frac{1}{2}, \; p(0, 1) = \frac{1}{4}, \; p(1, 0) = 0, \; p(1, 1) = \frac{1}{4}$.
Compute $H(X)$, $H(Y)$, $H(X, Y)$, $H(Y \mid X)$, and $I(X; Y)$ in bits ($\log_2$).

**Solution:**
- Marginals: $p_X = (3/4, 1/4)$, $p_Y = (1/2, 1/2)$.
- $H(X) = -\frac{3}{4}\log_2\frac{3}{4} - \frac{1}{4}\log_2\frac{1}{4} = \frac{3}{4}(2 - \log_2 3) + \frac{2}{4} = 2 - \frac{3}{4}\log_2 3 \approx 0.8113$ bits.
- $H(Y) = H_2(1/2) = 1.0$ bit.
- $H(X, Y) = -\frac{1}{2}\log_2\frac{1}{2} - \frac{1}{4}\log_2\frac{1}{4} - 0 - \frac{1}{4}\log_2\frac{1}{4} = 0.5 + 0.5 + 0.5 = 1.5$ bits.
- $H(Y \mid X) = H(X, Y) - H(X) = 1.5 - 0.8113 = 0.6887$ bits. (Check: $\frac{3}{4} H(Y \mid X=0) + \frac{1}{4} H(Y \mid X=1) = \frac{3}{4} H_2(1/3) + \frac{1}{4}(0) \approx 0.6887$!)
- $I(X; Y) = H(X) + H(Y) - H(X, Y) = 0.8113 + 1.0 - 1.5 = 0.3113$ bits.

---

### Type 2: Asymmetry of KL Divergence ($D(p \| q) \neq D(q \| p)$)
**Problem:** Let $p = (1/2, 1/2)$ and $q = (1/4, 3/4)$. Compute $D(p \| q)$ and $D(q \| p)$ in bits.

**Solution:**
- $D(p \| q) = \frac{1}{2}\log_2\frac{1/2}{1/4} + \frac{1}{2}\log_2\frac{1/2}{3/4} = \frac{1}{2}(1) + \frac{1}{2}(1 - \log_2 3) = 1 - 0.7925 = 0.2075$ bits.
- $D(q \| p) = \frac{1}{4}\log_2\frac{1/4}{1/2} + \frac{3}{4}\log_2\frac{3/4}{1/2} = \frac{1}{4}(-1) + \frac{3}{4}(\log_2 3 - 1) = \frac{3}{4}\log_2 3 - 1 \approx 0.1887$ bits.
Indeed $D(p \| q) \neq D(q \| p)$!
