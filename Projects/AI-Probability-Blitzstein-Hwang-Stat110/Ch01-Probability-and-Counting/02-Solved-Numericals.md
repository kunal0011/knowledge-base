# Chapter 1: Solved Numericals (All Problem Varieties)

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch01_counting.py](ch01_counting.py)

---

### Type 1: Complement & Birthday Problem (Without Replacement)
**Problem:** In a room of $k = 23$ people (365 equally likely birthdays, ignoring leap years), find the probability that **at least two** people share a birthday.

**Solution:**
Direct counting of "at least one match" has many overlap cases. Use the **complement** ("all 23 birthdays are distinct"):
- Total ways: $365^{23}$.
- All distinct: $365 \times 364 \times \dots \times (365 - 22)$.

$$
P(\text{at least 1 match}) = 1 - \frac{365 \times 364 \times \dots \times 343}{365^{23}} \approx 1 - 0.4927 = 0.5073 \; (50.73\%)
$$

---

### Type 2: Bose-Einstein (Stars & Bars) Counting
**Problem:** How many non-negative integer solutions $(x_1, x_2, x_3, x_4)$ satisfy $x_1 + x_2 + x_3 + x_4 = 10$? What if every $x_i \ge 1$?

**Solution:**
- **Non-negative ($x_i \ge 0$):** Distribute $k = 10$ identical stars among $n = 4$ bins:
  $\binom{4 + 10 - 1}{10} = \binom{13}{10} = \binom{13}{3} = \frac{13 \times 12 \times 11}{6} = 286$.
- **Positive ($x_i \ge 1$):** Pre-place $1$ star in each of the $4$ bins, leaving $10 - 4 = 6$ stars to distribute freely:
  $\binom{4 + 6 - 1}{6} = \binom{9}{6} = \binom{9}{3} = 84$.

---

### Type 3: Hypergeometric / Poker Hand Probability
**Problem:** From a standard 52-card deck, draw 5 cards. What is the probability of a **Full House** (3 of one rank + 2 of another rank)?

**Solution:**
- Total 5-card hands: $\binom{52}{5} = 2{,}598{,}960$.
- Favorable hands:
  1. Choose the rank for the 3-of-a-kind: $13$ ways.
  2. Choose 3 suits from 4 for that rank: $\binom{4}{3} = 4$ ways.
  3. Choose the rank for the pair (must differ!): $12$ ways.
  4. Choose 2 suits from 4 for that rank: $\binom{4}{2} = 6$ ways.
- Total favorable: $13 \times 4 \times 12 \times 6 = 3{,}744$.
- Probability: $\frac{3{,}744}{2{,}598{,}960} \approx 0.001441$ ($\approx 0.144\%$).

---

### Type 4: Inclusion-Exclusion (de Montmort's Hat-Check Problem)
**Problem:** $n = 4$ people toss their hats in a box and pick randomly. What is the probability that **at least one** person gets their own hat back?

**Solution:**
Let $A_i$ be the event that person $i$ gets their own hat.
- $P(A_i) = \frac{(n-1)!}{n!} = \frac{1}{n}$, and for any $k$ people, $P(A_{i_1} \cap \dots \cap A_{i_k}) = \frac{(n-k)!}{n!}$.
- By Inclusion-Exclusion:

$$
P\!\left(\bigcup_{i=1}^n A_i\right) = \sum_{k=1}^n (-1)^{k-1} \binom{n}{k} \frac{(n-k)!}{n!} = \sum_{k=1}^n \frac{(-1)^{k-1}}{k!}
$$

For $n = 4$: $1 - \frac{1}{2!} + \frac{1}{3!} - \frac{1}{4!} = 1 - \frac{1}{2} + \frac{1}{6} - \frac{1}{24} = \frac{15}{24} = 0.625$ (as $n \to \infty$, converges to $1 - e^{-1} \approx 0.6321$!).
