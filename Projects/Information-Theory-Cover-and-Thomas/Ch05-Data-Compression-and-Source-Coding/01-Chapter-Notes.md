# Chapter 5: Data Compression, Huffman Coding & Cross-Entropy

> **Reference:** Cover & Thomas, *Elements of Information Theory*, Ch. 5  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch05_compression.py](ch05_compression.py)

---

## 5.1 Kraft–McMillan Inequality & Prefix Codes

To decode a stream of variable-length codewords without commas, we use a **prefix-free (instantaneous) code**: no codeword is a prefix of any other codeword (each codeword sits at a **leaf** of a $D$-ary tree).

**Kraft–McMillan Inequality:** A prefix-free (or uniquely decodable) $D$-ary code with codeword lengths $l_1, \dots, l_m$ exists **if and only if**:

$$
\sum_{i=1}^m D^{-l_i} \le 1
$$

---

## 5.2 Fundamental Bounds, Huffman Codes & Cross-Entropy

1. **Entropy Lower Bound:** Every uniquely decodable code has average length $L = \sum p_i l_i \ge H_D(X)$.
2. **Shannon Code ($l_i = \lceil -\log_D p_i \rceil$):** Achieves $H_D(X) \le L < H_D(X) + 1$.
3. **Huffman Code (Optimal Prefix Code):** Repeatedly merge the two lowest-probability symbols into a parent node! Guaranteed $H(X) \le L_{\text{Huffman}} \le L_{\text{any prefix code}} < H(X) + 1$.
4. **Wrong-Code Penalty = KL Divergence (Cross-Entropy Loss!):**
   If the true distribution is $p$, but you build a code using wrong probabilities $q$ ($l_i \approx \log_2 \frac{1}{q_i}$), your average code length is **Cross-Entropy**:

$$
H(p, q) = \sum_{i} p_i \log_2 \frac{1}{q_i} = H(p) + D(p \| q)
$$

   - $H(p)$ = irreducible true information content.
   - $D(p \| q)$ = **wasted bits** from using the wrong model $q$ instead of $p$!
   - **LLM Training Connection:** Next-token Cross-Entropy loss $\mathcal{L}_{\text{CE}}(\theta) = -\log q_\theta(x_t \mid x_{<t})$ directly minimizes $H(p_{\text{data}}, q_\theta) = H(p_{\text{data}}) + D(p_{\text{data}} \| q_\theta)$!

---

## 5.3 Step-by-Step "Trivial" Details Explained

- **Why does $\sum D^{-l_i} \le 1$ hold for prefix codes?**
  Picture a full $D$-ary tree of depth $L_{\max}$. A codeword of length $l_i$ sits at depth $l_i$ and **blocks** all $D^{L_{\max} - l_i}$ leaves underneath it (fraction $D^{-l_i}$ of the tree's leaves!). Because no codeword is a prefix of another, their blocked leaf sets never overlap — so the sum of blocked fractions $\sum D^{-l_i}$ can never exceed $1$!
- **Why does $H(p) \le L$ follow from Kraft + KL?**
  Define implied probabilities $r_i = \frac{D^{-l_i}}{c}$ where $c = \sum D^{-l_i} \le 1$. Then $L - H_D(p) = D_D(p \| r) + \log_D(1/c) \ge 0 + 0 = 0$!
