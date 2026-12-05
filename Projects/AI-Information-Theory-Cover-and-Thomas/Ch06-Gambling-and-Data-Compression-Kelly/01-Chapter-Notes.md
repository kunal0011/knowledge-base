# Chapter 6: Gambling, Data Compression & The Kelly Criterion

> **Reference:** Cover & Thomas, *Elements of Information Theory*, Ch. 6  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch06_kelly.py](ch06_kelly.py)

---

## 6.1 Horse Race Betting & The Kelly Criterion ($b^* = p$)

Suppose $m$ horses run in a race; horse $i$ wins with probability $p_i$ and pays odds $o_i$ for $\$1$ bet. You split 100% of your wealth across horses with fractions $b = (b_1, \dots, b_m)$ ($\sum b_i = 1, b_i \ge 0$).
After $n$ independent races, your wealth multiplies to $S_n = \prod_{k=1}^n b_{X_k} o_{X_k} \doteq 2^{n W(b, p)}$, where the **doubling rate** is:

$$
W(b, p) = \sum_{i=1}^m p_i \log_2(b_i o_i)
$$

**Kelly's Theorem:** To maximize long-run wealth growth $W(b, p)$, bet **proportional to the true probabilities** ($b^* = p$), achieving:

$$
W^*(p) = \sum_{i=1}^m p_i \log_2 o_i - H(p)
$$

*(And for fair odds $\sum 1/o_i = 1$, $W^*(p) = \log_2 m - H(p)$ when $o_i = m$: lower entropy = faster wealth growth!)*

---

## 6.2 Value of Side Information = Mutual Information $I(X; Y)$

If an insider gives you side information $Y$ before the race, your optimal bet becomes $b^*(x \mid y) = p(x \mid y)$, raising your doubling rate from $W^*$ to $W^*(X \mid Y)$. The exact extra growth rate is:

$$
\Delta W = W^*(X \mid Y) - W^*(X) = I(X; Y) \quad \text{bits/race!}
$$

---

## 6.3 Step-by-Step "Trivial" Details Explained

- **Why isn't betting 100% on the most likely horse optimal?**
  If horse 1 has $p_1 = 0.7$ and you bet $100\%$ on horse 1 ($b_1 = 1, b_2 = 0$), the first time horse 2 wins (30% chance!), your wealth multiplies by **$0$** — you go **permanently bankrupt** ($W = -\infty$)! Kelly betting ($b = p$) maximizes $\mathbb{E}[\log S_n]$, balancing growth against ruin.
