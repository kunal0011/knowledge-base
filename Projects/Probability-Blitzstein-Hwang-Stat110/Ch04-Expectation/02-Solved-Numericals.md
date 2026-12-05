# Chapter 4: Solved Numericals (All Problem Varieties)

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch04_expectation.py](ch04_expectation.py)

---

### Type 1: Indicator RVs (Hat-Check Expected Matches)
**Problem:** $n = 100$ people toss their hats in a box and pick randomly. Find the **expected number** of people who get their own hat back.

**Solution:**
Let $X = I_1 + I_2 + \dots + I_{100}$, where $I_j = 1$ if person $j$ gets their own hat.
Even though $I_1, \dots, I_{100}$ are **dependent**, Linearity of Expectation always holds:
- $\mathbb{E}[I_j] = P(\text{person } j \text{ gets own hat}) = \frac{1}{100}$.
- $\mathbb{E}[X] = \sum_{j=1}^{100} \frac{1}{100} = 1$! (Always $1$, for *any* $n \ge 1$!)

---

### Type 2: Coupon Collector Problem (First Success RVs)
**Problem:** Each cereal box contains 1 of $n = 4$ equally likely toys. What is the expected number of boxes you must buy to collect all $4$ toys?

**Solution:**
Split total boxes $T = T_1 + T_2 + T_3 + T_4$, where $T_k$ is the boxes needed to get the $k$-th *new* toy after already having $k - 1$ toys:
- $T_1 = 1$ (first box is always new, $\operatorname{FS}(1)$).
- $T_2 \sim \operatorname{FS}(3/4) \implies \mathbb{E}[T_2] = 4/3$.
- $T_3 \sim \operatorname{FS}(2/4) \implies \mathbb{E}[T_3] = 4/2 = 2$.
- $T_4 \sim \operatorname{FS}(1/4) \implies \mathbb{E}[T_4] = 4/1 = 4$.
Total expected boxes: $\mathbb{E}[T] = 4\left(1 + \frac{1}{2} + \frac{1}{3} + \frac{1}{4}\right) = 4 \cdot \frac{25}{12} = \frac{25}{3} \approx 8.333$.

---

### Type 3: Hypergeometric Mean & Variance Comparison
**Problem:** From $w = 6$ white and $b = 4$ black balls ($N = 10$), draw $n = 3$ balls **without** replacement. Find $\mathbb{E}[X]$ using Indicator RVs.

**Solution:**
Let $X = I_1 + I_2 + I_3$, where $I_j = 1$ if the $j$-th drawn ball is white. By symmetry, every position $j$ has $P(I_j = 1) = \frac{6}{10} = 0.6$.
Thus $\mathbb{E}[X] = 3 \times 0.6 = 1.8$ (same mean as $\operatorname{Bin}(3, 0.6)$!).

---

### Type 4: LOTUS & Variance Calculation
**Problem:** Let $X \sim \operatorname{Pois}(\lambda = 2)$. Compute $\mathbb{E}[X^2]$ and $\mathbb{E}[2^X]$ using LOTUS.

**Solution:**
- $\mathbb{E}[X] = 2$, $\operatorname{Var}(X) = 2 \implies \mathbb{E}[X^2] = \operatorname{Var}(X) + (\mathbb{E}[X])^2 = 2 + 4 = 6$.
- By LOTUS:

$$
\mathbb{E}[2^X] = \sum_{k=0}^\infty 2^k \frac{e^{-2} 2^k}{k!} = e^{-2} \sum_{k=0}^\infty \frac{4^k}{k!} = e^{-2} e^4 = e^2 \approx 7.3891
$$
