# Chapter 2: Solved Numericals (All Problem Varieties)

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch02_conditional.py](ch02_conditional.py)

---

### Type 1: Bayes' Rule & Rare Disease Testing (Base Rate)
**Problem:** A disease affects $1\%$ of the population ($P(D) = 0.01$). A test has $95\%$ sensitivity ($P(+ \mid D) = 0.95$) and $5\%$ false-positive rate ($P(+ \mid D^c) = 0.05$). Find $P(D \mid +)$ and the posterior odds.

**Solution:**
1. LOTP: $P(+) = P(+\mid D)P(D) + P(+\mid D^c)P(D^c) = (0.95)(0.01) + (0.05)(0.99) = 0.0095 + 0.0495 = 0.0590$.
2. Bayes' Rule: $P(D \mid +) = \frac{0.0095}{0.0590} = \frac{95}{590} \approx 0.1610$ ($16.1\%$).
3. Odds check: Prior odds $= \frac{0.01}{0.99} = \frac{1}{99}$. Likelihood ratio $= \frac{0.95}{0.05} = 19$. Posterior odds $= \frac{19}{99} \implies P(D\mid +) = \frac{19}{19+99} = \frac{19}{118} \approx 0.1610$.

---

### Type 2: Sequential Bayes Updating (Two Independent Tests)
**Problem:** Using Type 1, suppose the same patient takes a **second** conditionally independent test (given $D$ or $D^c$) and tests positive again ($+_2$). Find $P(D \mid +_1, +_2)$.

**Solution:**
Use the odds form! Start from posterior odds after test 1 ($\frac{19}{99}$) and multiply by the likelihood ratio ($19$) again:

$$
\text{Posterior Odds} = \frac{19}{99} \times 19 = \frac{361}{99} \implies P(D \mid +_1, +_2) = \frac{361}{361 + 99} = \frac{361}{460} \approx 0.7848 \; (78.48\%)
$$

---

### Type 3: Law of Total Probability with Recursion (Gambler / First-Step Analysis)
**Problem:** Two players $A$ and $B$ take turns flipping a fair coin ($A$ goes first). The first to flip Heads wins. Find $P(A \text{ wins})$.

**Solution:**
Let $p = P(A \text{ wins})$.
- On flip 1: $A$ flips Heads with prob $\frac{1}{2}$ (wins immediately!).
- With prob $\frac{1}{2}$, $A$ flips Tails; now it is $B$'s turn in the **exact same game**! By symmetry, $B$ wins from here with probability $p$, so $A$ wins with probability $1 - p$.

$$
p = \frac{1}{2}(1) + \frac{1}{2}(1 - p) \implies p = 1 - \frac{p}{2} \implies \frac{3}{2} p = 1 \implies p = \frac{2}{3}
$$

---

### Type 4: Pairwise vs. Mutual Independence Check
**Problem:** Toss a fair coin twice ($HH, HT, TH, TT$). Let $A = \{\text{1st is H}\}$, $B = \{\text{2nd is H}\}$, $C = \{\text{both tosses match}\}$. Verify pairwise independence and non-mutual independence.

**Solution:**
- $P(A) = P(B) = P(C) = \frac{1}{2}$.
- $P(A \cap B) = P(\{HH\}) = \frac{1}{4} = P(A)P(B)$.
- $P(A \cap C) = P(\{HH\}) = \frac{1}{4} = P(A)P(C)$.
- $P(B \cap C) = P(\{HH\}) = \frac{1}{4} = P(B)P(C)$.
- Yet $P(A \cap B \cap C) = P(\{HH\}) = \frac{1}{4} \neq \frac{1}{8} = P(A)P(B)P(C)$!
