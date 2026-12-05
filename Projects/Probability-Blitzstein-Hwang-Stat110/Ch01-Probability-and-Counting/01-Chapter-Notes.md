# Chapter 1: Probability and Counting

> **Reference:** Blitzstein & Hwang, *Introduction to Probability*, Ch. 1  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch01_counting.py](ch01_counting.py)

---

## 1.1 Sample Spaces, Events & The Naive Definition

### Beginner's Intuition: What Is a Probability Space?
Before calculating any chance, you must clearly define **what can happen**:
- **Sample Space ($S$):** The set of *all* possible outcomes of an experiment (e.g., rolling two dice gives $36$ ordered pairs $(i, j)$).
- **Event ($A \subseteq S$):** A subset of outcomes we care about (e.g., *"the sum is 7"*).

When every outcome in a finite sample space $S$ is **equally likely**, we get the **Naive Definition of Probability**:

$$
P_{\text{naive}}(A) = \frac{|A|}{|S|} = \frac{\text{number of favorable outcomes}}{\text{total number of equally likely outcomes}}
$$

> **Common Beginner Misconception:** Never apply the naive definition when outcomes are *not* equally likely! For example, when flipping two coins, $\{HH, HT, TH, TT\}$ are equally likely, whereas *"number of heads $\in \{0, 1, 2\}$"* is **not** ($1$ head happens twice as often as $0$ or $2$).

---

## 1.2 The Four Counting Scenarios (Sampling Table)

Almost every counting problem asks: *"We are choosing $k$ items from $n$ distinct items. Does **order matter**, and do we **replace** each item after picking?"*

| | **Order Matters** (Permutations / Sequences) | **Order Doesn't Matter** (Combinations / Subsets) |
| :--- | :---: | :---: |
| **With Replacement** | $n^k$ | $\binom{n + k - 1}{k}$ *(Bose-Einstein / Stars & Bars)* |
| **Without Replacement** | $n(n-1)\cdots(n-k+1) = \frac{n!}{(n-k)!}$ | $\binom{n}{k} = \frac{n!}{k!(n-k)!}$ |

### Why Bose-Einstein $\binom{n + k - 1}{k}$ Works (Stars and Bars!)
Suppose you want to distribute $k = 5$ identical coins among $n = 3$ people (order of coins doesn't matter, and one person can get multiple coins = with replacement!).
Line up $k = 5$ stars ($\star\star\star\star\star$) and $n - 1 = 2$ dividers ($||$). Every arrangement like $\star\star \mid \star \mid \star\star$ gives person 1 two coins, person 2 one coin, person 3 two coins.
There are $k + n - 1$ total slots, and we just choose which $k$ slots hold stars: $\binom{n + k - 1}{k}$!

---

## 1.3 Story Proofs (Thinking Instead of Grinding Algebra)

A **Story Proof** proves an algebraic identity by counting the **exact same scenario in two different ways**.
- **Example (Vandermonde's Identity):** $\sum_{k=0}^r \binom{m}{k} \binom{n}{r - k} = \binom{m + n}{r}$.
  - *Story:* Choose a committee of size $r$ from $m$ engineers and $n$ designers. Right side: pick $r$ from $m + n$ directly. Left side: pick $k$ engineers and $r - k$ designers, summed over all $k$!
- **Example (Team Captain):** $n \binom{n-1}{k-1} = k \binom{n}{k}$.
  - *Story:* Pick a team of $k$ people from $n$, with $1$ designated captain. Left side: pick the captain first ($n$ ways), then $k-1$ teammates. Right side: pick the team of $k$ first, then pick $1$ captain from the $k$!

---

## 1.4 The Non-Naive Axioms & Inclusion-Exclusion

For general (possibly unequal or infinite) probability spaces, Kolmogorov's **3 Axioms** govern everything:
1. **Non-negativity:** $P(A) \ge 0$.
2. **Normalization:** $P(S) = 1$.
3. **Countable Additivity:** For *disjoint* (mutually exclusive) events $A_1, A_2, \dots$:

$$
P\!\left(\bigcup_{i=1}^\infty A_i\right) = \sum_{i=1}^\infty P(A_i)
$$

From these 3 axioms alone, we get **Complement** ($P(A^c) = 1 - P(A)$) and **Inclusion-Exclusion** (never double-count overlaps!):

$$
P(A \cup B) = P(A) + P(B) - P(A \cap B)
$$

For $n$ events, alternate $+$, $-$, $+$: $P(\bigcup_{i=1}^n A_i) = \sum_i P(A_i) - \sum_{i<j} P(A_i \cap A_j) + \sum_{i<j<k} P(A_i \cap A_j \cap A_k) - \dots$

---

## 1.5 Step-by-Step "Trivial" Details Explained

- **Why does $0! = 1$?** $n!$ counts the number of ways to arrange $n$ objects. There is **1** way to arrange $0$ objects (do nothing!). Also, to keep $\binom{n}{n} = \frac{n!}{n!0!} = 1$ consistent, $0!$ *must* be $1$.
- **Why $\binom{n}{k} = \frac{n!}{k!(n-k)!}$?** Pick $k$ items in order: $n(n-1)\cdots(n-k+1) = \frac{n!}{(n-k)!}$ ways. Since order doesn't matter, every group of $k$ items was counted $k!$ times, so divide by $k!$.
- **Why does 3-event Inclusion-Exclusion *add back* $P(A \cap B \cap C)$?**
  Suppose an outcome $x$ is in all three ($A \cap B \cap C$).
  - $P(A) + P(B) + P(C)$ counts $x$ **$+3$ times**.
  - $-P(A\cap B) - P(A\cap C) - P(B\cap C)$ subtracts $x$ **$-3$ times** (now counted $3 - 3 = 0$ times!).
  - Adding $+P(A \cap B \cap C)$ brings the net count back to **$1$**!
