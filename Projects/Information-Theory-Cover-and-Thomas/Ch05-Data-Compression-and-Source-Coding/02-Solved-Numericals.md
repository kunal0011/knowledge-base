# Chapter 5: Solved Numericals

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch05_compression.py](ch05_compression.py)

---

### Type 1: Kraft Inequality Check & Optimal Huffman Code
**Problem:** A source has 5 symbols with probabilities $p = [0.35, 0.25, 0.20, 0.12, 0.08]$.
1. Compute entropy $H(X)$.
2. Construct a binary Huffman code and compare average length $L$ to $H(X)$.

**Solution:**
1. $H(X) = -\big(0.35\log_2 0.35 + 0.25\log_2 0.25 + 0.20\log_2 0.20 + 0.12\log_2 0.12 + 0.08\log_2 0.08\big) \approx 2.1531$ bits.
2. **Huffman Merging:**
   - Merge $0.12 + 0.08 = 0.20$. Remaining: $[0.35, 0.25, 0.20, 0.20^*]$.
   - Merge $0.20 + 0.20^* = 0.40$. Remaining: $[0.40^*, 0.35, 0.25]$.
   - Merge $0.35 + 0.25 = 0.60$. Remaining: $[0.60^*, 0.40^*]$.
   - Codeword lengths: $0.35 \to 2$, $0.25 \to 2$, $0.20 \to 2$, $0.12 \to 3$, $0.08 \to 3$.
   - Kraft check: $3 \cdot 2^{-2} + 2 \cdot 2^{-3} = \frac{3}{4} + \frac{1}{4} = 1 \le 1$.
   - Average length: $L = 2(0.35 + 0.25 + 0.20) + 3(0.12 + 0.08) = 1.60 + 0.60 = 2.20$ bits ($H(X) \le 2.20 < H(X) + 1$).

---

### Type 2: Wrong-Code Penalty (Cross-Entropy = $H(p) + D(p \| q)$)
**Problem:** True symbol probabilities are $p = [1/2, 1/4, 1/8, 1/8]$, but you use uniform code lengths $l = [2, 2, 2, 2]$ (corresponding to $q = [1/4, 1/4, 1/4, 1/4]$). Compute $H(p)$, $L_{\text{wrong}}$, and verify $L_{\text{wrong}} - H(p) = D(p \| q)$.

**Solution:**
- $H(p) = \frac{1}{2}(1) + \frac{1}{4}(2) + \frac{1}{8}(3) + \frac{1}{8}(3) = 1.75$ bits.
- $L_{\text{wrong}} = 2.00$ bits.
- $D(p \| q) = \frac{1}{2}\log_2\frac{1/2}{1/4} + \frac{1}{4}\log_2\frac{1/4}{1/4} + 2\cdot\frac{1}{8}\log_2\frac{1/8}{1/4} = 0.5 + 0 - 0.25 = 0.25$ bits $= 2.00 - 1.75$!
