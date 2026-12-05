# Chapter 3: Dynamic Programming & Greedy Algorithms (Deep Dive)

## 1. Beginner Intuition
Both Greedy and Dynamic Programming solve optimization problems with **optimal substructure** (an optimal solution is built from optimal solutions to subproblems).
- **Use Greedy** when you can prove the **Greedy-Choice Property** via an *exchange argument* (swapping any non-greedy choice in an optimal solution for the greedy choice never makes it worse).
- **Use Dynamic Programming** when choices interact across subproblems, so you must evaluate all valid transitions and memoize/tabulate overlapping subproblems.

## 2. Core Mathematics

### 2.1 Edit Distance (Levenshtein, $O(mn)$)
Minimum insertions, deletions, and substitutions to transform $A[1..m]$ into $B[1..n]$:
$$dp[i][j] = \begin{cases} i & j = 0, \\ j & i = 0, \\ dp[i-1][j-1] & A[i] = B[j], \\ 1 + \min\big(dp[i-1][j],\; dp[i][j-1],\; dp[i-1][j-1]\big) & A[i] \ne B[j]. \end{cases}$$

### 2.2 Matrix Chain Multiplication ($O(n^3)$ Interval DP)
Given matrices $A_1 \cdots A_n$ where $A_i$ has shape $p_{i-1} \times p_i$:
$$m[i, j] = \min_{i \le k < j} \Big(m[i, k] + m[k+1, j] + p_{i-1} p_k p_j\Big).$$
Parenthesization order can change FLOPs by orders of magnitude (e.g. $(10\times 100)(100\times 5)(5\times 50)$: $75{,}000$ vs. $7{,}500$ FLOPs!).

### 2.3 Greedy Exchange Argument: Huffman Optimality Proof
**Claim:** There exists an optimal prefix-free tree in which the two lowest-frequency symbols $a, b$ are **siblings at maximum depth**.
**Proof:** Take any optimal tree $T^*$, and let $x, y$ be siblings at maximum depth $d_{\max}$. Swap $a \leftrightarrow x$ and $b \leftrightarrow y$ to form $T'$. Because $f_a \le f_x$, $f_b \le f_y$, and $d(x) = d(y) \ge d(a), d(b)$:
$$\text{Cost}(T^*) - \text{Cost}(T') = (f_x - f_a)(d_{\max} - d(a)) + (f_y - f_b)(d_{\max} - d(b)) \ge 0.$$
So $T'$ is also optimal! Merging $a, b$ into $ab$ reduces the problem to $n-1$ symbols, completing induction!

---

## 3. Step-by-Step "Trivial" Details Explained
1. **How do you reconstruct the actual chosen items in 0/1 Knapsack (not just the max value)?**
   Keep the 2D table `dp[i][c]` (or parent pointers). Starting at $(i=n, c=W)$: if `dp[i][c] != dp[i-1][c]`, then item $i$ **was taken**, so record $i$ and move to $(i-1, c - w_i)$; otherwise move to $(i-1, c)$.
2. **Why does Interval DP (`m[i, j]`) loop over chain length $L = 2 \dots n$ instead of $i = 1 \dots n$?**
   Because `m[i, j]` depends on shorter intervals `[i, k]` and `[k+1, j]`. Filling the table in increasing order of interval length $L = j - i + 1$ guarantees all subproblems are already solved!
3. **What is the difference between Weighted Interval Scheduling (DP) and Unweighted Activity Selection (Greedy)?**
   In unweighted Activity Selection, sorting by **earliest finish time** is optimal because finishing earlier always leaves maximum room for future jobs. When jobs have arbitrary **weights/profits**, a short early job might block a huge overlapping job, so you need DP: $dp[i] = \max(dp[i-1],\; w_i + dp[p(i)])$ where $p(i)$ is the last non-overlapping job before $i$.
