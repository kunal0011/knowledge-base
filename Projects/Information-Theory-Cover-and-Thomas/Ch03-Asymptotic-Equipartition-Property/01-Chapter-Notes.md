# Chapter 3: Asymptotic Equipartition Property (AEP)

> **Reference:** Cover & Thomas, *Elements of Information Theory*, Ch. 3  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch03_aep.py](ch03_aep.py)

---

## 3.1 The AEP Theorem (LLN for Log-Probabilities)

If $X_1, X_2, \dots, X_n$ are i.i.d. $\sim p(x)$, then $-\log_2 p(X_i)$ are i.i.d. RVs with mean $\mathbb{E}[-\log_2 p(X_i)] = H(X)$! By the Weak Law of Large Numbers:

$$
-\frac{1}{n} \log_2 p(X_1, \dots, X_n) = -\frac{1}{n} \sum_{i=1}^n \log_2 p(X_i) \xrightarrow{P} H(X)
$$

---

## 3.2 The Typical Set $A_\epsilon^{(n)}$ & Data Compression

The **typical set** $A_\epsilon^{(n)}$ consists of all length-$n$ sequences $(x_1, \dots, x_n)$ whose probability satisfies:

$$
2^{-n(H(X) + \epsilon)} \le p(x_1, \dots, x_n) \le 2^{-n(H(X) - \epsilon)}
$$

**Three Miraculous Properties (for large $n$):**
1. $P(X^n \in A_\epsilon^{(n)}) > 1 - \epsilon$ (**almost all probability** lives inside the typical set!).
2. $|A_\epsilon^{(n)}| \le 2^{n(H(X) + \epsilon)}$ (and $\ge (1 - \epsilon) 2^{n(H(X) - \epsilon)}$).
3. Every typical sequence is **almost equally likely** with probability $\approx 2^{-n H(X)}$!

**Why this proves Shannon's Source Coding Theorem:** Index the $\approx 2^{n H(X)}$ typical sequences using **$n(H(X) + \epsilon)$ bits** (plus 1 flag bit); atypical sequences are so rare they add negligible overhead!

---

## 3.3 Step-by-Step "Trivial" Details Explained

- **Wait: for a biased coin ($p = 0.9$ Heads, $0.1$ Tails), the *most probable* single sequence is $HHH\dots H$ (prob $0.9^n$), yet $HHH\dots H$ is NOT in the typical set! Why?**
  Because there is only **1** sequence with all $H$s! Typical sequences have $\approx 0.9n$ Heads and $\approx 0.1n$ Tails. Each individual typical sequence has smaller probability ($0.9^{0.9n} 0.1^{0.1n} \approx 2^{-n H_2(0.9)}$), **but** there are $\binom{n}{0.9n} \approx 2^{n H_2(0.9)}$ of them — so together they capture $\approx 100\%$ of the probability!
