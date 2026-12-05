# Chapter 12: Dynamic Programming — Pattern Guide

> **Navigation:** [← Graphs](../11.%20Graphs/pattern.md) | [Coding Home](../README.md) | [Masterclass Index](../Coding%20-%20LeetCode%20Masterclass%20Index.md) | [Next: Greedy →](../13.%20Greedy/pattern.md)

---

## 1. Core Intuition & Complexity Cheat Sheet

Dynamic Programming solves optimization and counting problems with **Overlapping Subproblems** and **Optimal Substructure** by caching subproblem states (`dp[state]`). Every DP problem is defined by three choices: **(1) State representation, (2) Transition recurrence, (3) Base cases & iteration order (for space optimization)**.

**Reach for DP when you see:**
- *"Count total number of ways"*, *"minimum/maximum cost"*, *"is it possible to partition/reach"*.
- Choices at step $i$ affect future feasibility or conflict with neighbors (unlike Greedy, local choices aren't provably safe).

| DP Variety | Typical State | Loop Direction / Space Opt |
| :--- | :--- | :--- |
| 1D Linear / Kadane | `dp[i]` | $O(1)$ rolling variables |
| Finite State Machine | `(hold, sold, rest)` | $O(1)$ or $O(K)$ rolling |
| 0/1 Knapsack | `dp[w]` | **Backward** `w = W .. item` |
| Unbounded Knapsack | `dp[w]` | **Forward** `w = item .. W` |
| 2D Grid / 2-String | `dp[i][j]` | Rolling 1D row (`O(N)`) |
| Interval DP | `dp[i][j]` on `[i..j]` | Outer loop: **length `L = 2..N`** |

---

## 2. Pattern Ideation & Decision Flowchart

```mermaid
flowchart TD
    A["Dynamic Programming Problem"] --> B{"Single sequence /<br/>linear decisions?"}
    B -- "Fibonacci / House Robber / Kadane" --> P1["Pattern 1: 1D Linear & Kadane DP"]
    B -- "Buy/Sell Stock or Cooldown" --> P2["Pattern 2: Finite State Machine DP"]
    A --> C{"Subset sum, Target,<br/>or Coins?"}
    C -- "Each item once (0/1) or unlimited" --> P3["Pattern 3: 0/1 & Unbounded Knapsack"]
    A --> D{"2D Grid or<br/>Two Strings?"}
    D -- "Grid paths / Squares / Matrix" --> P4["Pattern 4: 2D Grid DP"]
    D -- "Edit distance / LCS / Regex / Matching" --> P5["Pattern 5: Two-String Alignment DP"]
    A --> E{"Subsequence LIS,<br/>Palindromes, or Intervals?"}
    E -- "LIS / Envelopes / Arithmetic" --> P6["Pattern 6: LIS & Subsequence DP"]
    E -- "Burst Balloons / Palindromes / Minimax" --> P7["Pattern 7: Interval & Game Theory DP"]
    E -- "Trees, Bitmasks, or Math" --> P8["Pattern 8: Tree DP, Partition & Math DP"]
```

---

## 3. Sub-Patterns, Short Notes, Techniques & Chapter Problems

### Pattern 1: 1D Linear, Kadane's & Jump / Staircase DP
- **Core Idea:** `dp[i]` depends on a fixed window of prior states (`dp[i-1]`, `dp[i-2]`, etc.), allowing $O(1)$ space rolling variables.
- **Short Notes & Techniques by Variety:**
  - **Circular Array Trick (LC 213):** Break the circle by taking `max(rob(nums[:-1]), rob(nums[1:]))` (first and last cannot both be robbed!). Guard `if len(nums) == 1: return nums[0]`.
  - **Kadane's w/ Sign Flips (LC 152):** Maintain **both** `curr_max` and `curr_min` because multiplying by a negative number swaps max and min!
  - **Decode Ways (LC 91):** `'0'` cannot start a 1-digit decode (`s[i] != '0' -> dp[i] += dp[i-1]`); 2-digit decode is valid iff `10 <= int(s[i-2:i]) <= 26`.
- **Problems:**
  - [LeetCode 509 - Fibonacci Number](./LeetCode%20509%20-%20Fibonacci%20Number.md) *(Easy)* — Base rolling-variable recurrence.
  - [LeetCode 70 - Climbing Stairs](./LeetCode%2070%20-%20Climbing%20Stairs.md) *(Easy)* — `dp[i] = dp[i-1] + dp[i-2]`.
  - [LeetCode 746 - Min Cost Climbing Stairs](./LeetCode%20746%20-%20Min%20Cost%20Climbing%20Stairs.md) *(Easy)* — $O(1)$ space min-cost Fibonacci.
  - [LeetCode 198 - House Robber](./LeetCode%20198%20-%20House%20Robber.md) *(Medium)* — `max(skip, take + dp[i-2])`.
  - [LeetCode 213 - House Robber II](./LeetCode%20213%20-%20House%20Robber%20II.md) *(Medium)* — Circular array: `max(rob(nums[:-1]), rob(nums[1:]))`.
  - [LeetCode 53 - Maximum Subarray](./LeetCode%2053%20-%20Maximum%20Subarray.md) *(Medium)* — Kadane's algorithm.
  - [LeetCode 152 - Maximum Product Subarray](./LeetCode%20152%20-%20Maximum%20Product%20Subarray.md) *(Medium)* — Track both `curr_max` and `curr_min` (negative flips).
  - [LeetCode 91 - Decode Ways](./LeetCode%2091%20-%20Decode%20Ways.md) *(Medium)* — 1-digit & 2-digit valid decode transitions.
  - [LeetCode 139 - Word Break](./LeetCode%20139%20-%20Word%20Break.md) *(Medium)* — `dp[i] = any(dp[j] and s[j:i] in wordSet)`.
  - [LeetCode 140 - Word Break II](./LeetCode%20140%20-%20Word%20Break%20II.md) *(Hard)* — Memoized DFS reconstructing all sentences.
  - [LeetCode 472 - Concatenated Words](./LeetCode%20472%20-%20Concatenated%20Words.md) *(Hard)* — Word Break over sorted dictionary.
  - [LeetCode 42 - Trapping Rain Water](./LeetCode%2042%20-%20Trapping%20Rain%20Water.md) *(Hard)* — Prefix max + suffix max arrays.
  - [LeetCode 45 - Jump Game II](./LeetCode%2045%20-%20Jump%20Game%20II.md) *(Medium)* & [LeetCode 55 - Jump Game](./LeetCode%2055%20-%20Jump%20Game.md) *(Medium)* — Reachability / greedy-window DP.
  - [LeetCode 32 - Longest Valid Parentheses](./LeetCode%2032%20-%20Longest%20Valid%20Parentheses.md) *(Hard)* — `dp[i]` ending at `)`.
  - [LeetCode 413 - Arithmetic Slices](./LeetCode%20413%20-%20Arithmetic%20Slices.md) *(Medium)* — Contiguous difference recurrence.

---

### Pattern 2: Finite State Machine DP (Stock Trading)
- **Core Idea:** Model explicit states like `(held, not_held, cooldown)` or `k` transactions (`buy[j], sell[j]`) and transition across days in $O(1)$ or $O(K)$ space.
- **Short Notes & Techniques:**
  - **Cooldown FSM (LC 309):** `hold = max(hold, rest - p)`, `sold = hold + p`, `rest = max(rest, sold)` (use simultaneous/saved `prev_sold`!).
  - **$K$ Transactions (LC 188):** If `k >= len(prices) // 2`, it reduces to unlimited transactions (LC 122) in $O(N)$! Otherwise track `buy[j] = max(buy[j], sell[j-1] - p)` and `sell[j] = max(sell[j], buy[j] + p)`.
- **Problems:**
  - [LeetCode 121 - Best Time to Buy and Sell Stock](./LeetCode%20121%20-%20Best%20Time%20to%20Buy%20and%20Sell%20Stock.md) *(Easy)* — 1 transaction (`min_price, max_profit`).
  - [LeetCode 122 - Best Time to Buy and Sell Stock II](./LeetCode%20122%20-%20Best%20Time%20to%20Buy%20and%20Sell%20Stock%20II.md) *(Medium)* — Unlimited transactions.
  - [LeetCode 123 - Best Time to Buy and Sell Stock III](./LeetCode%20123%20-%20Best%20Time%20to%20Buy%20and%20Sell%20Stock%20III.md) *(Hard)* — At most 2 transactions (`buy1, sell1, buy2, sell2`).
  - [LeetCode 188 - Best Time to Buy and Sell Stock IV](./LeetCode%20188%20-%20Best%20Time%20to%20Buy%20and%20Sell%20Stock%20IV.md) *(Hard)* — Generalized $K$ transactions.
  - [LeetCode 309 - Best Time to Buy and Sell Stock with Cooldown](./LeetCode%20309%20-%20Best%20Time%20to%20Buy%20and%20Sell%20Stock%20with%20Cooldown.md) *(Medium)* — 3-state FSM (`hold, sold, rest`).

---

### Pattern 3: 0/1 & Unbounded Knapsack
- **Core Idea:** Loop direction and loop nesting control reuse and order-sensitivity!
- **Short Notes & Techniques by Variety:**
  - **0/1 Knapsack (Backward `w`):** `for item in nums: for w in range(target, item - 1, -1):` ensures each item is used at most once.
  - **Unbounded Knapsack — Combinations vs. Permutations:**
    - `coins` **outer**, `w` **inner (forward)** $\implies$ **Combinations** (`1+2` and `2+1` counted once, LC 518).
    - `w` **outer**, `nums` **inner** $\implies$ **Permutations** (`1+2` and `2+1` counted separately, LC 377).
  - **Algebraic Reduction (LC 494 Target Sum):** Partition into $+P$ and $-N$: $P - N = \text{target}$ and $P + N = \text{total} \implies P = (\text{total} + \text{target}) // 2$. Guard `(total + target) % 2 != 0` or `abs(target) > total`.
- **Problems:**
  - [LeetCode 416 - Partition Equal Subset Sum](./LeetCode%20416%20-%20Partition%20Equal%20Subset%20Sum.md) *(Medium)* — 0/1 Knapsack boolean reachability.
  - [LeetCode 494 - Target Sum](./LeetCode%20494%20-%20Target%20Sum.md) *(Medium)* — Algebraic reduction to subset sum `(total + target) // 2`.
  - [LeetCode 322 - Coin Change](./LeetCode%20322%20-%20Coin%20Change.md) *(Medium)* — Unbounded Knapsack min coins.
  - [LeetCode 518 - Coin Change II](./LeetCode%20518%20-%20Coin%20Change%20II.md) *(Medium)* — Unbounded Knapsack combinations (`coins` outer loop).
  - [LeetCode 377 - Combination Sum IV](./LeetCode%20377%20-%20Combination%20Sum%20IV.md) *(Medium)* — Unbounded permutations (`target` outer loop).
  - [LeetCode 279 - Perfect Squares](./LeetCode%20279%20-%20Perfect%20Squares.md) *(Medium)* — Unbounded Knapsack with squares (or BFS).
  - [LeetCode 638 - Shopping Offers](./LeetCode%20638%20-%20Shopping%20Offers.md) *(Medium)* — Multi-dimensional unbounded knapsack with tuple memoization.

---

### Pattern 4: 2D Grid & Matrix DP
- **Core Idea:** `dp[r][c]` combines top `(r-1, c)` and left `(r, c-1)` (or bottom-up from destination for Dungeon Game).
- **Short Notes & Techniques by Variety:**
  - **Forward vs. Reverse Grid DP (LC 174 Dungeon Game):** Forward DP fails because a path with higher current HP might have lower max-min-HP later. Compute **backward** from `(m-1, n-1)`: `need = min(dp[r+1][c], dp[r][c+1]) - dungeon[r][c]`; `dp[r][c] = max(1, need)`.
  - **Maximal Square (LC 221):** `dp[r][c]` = side length of largest all-`1` square ending at `(r, c)` as bottom-right corner: `1 + min(top, left, top_left)`.
- **Problems:**
  - [LeetCode 62 - Unique Paths](./LeetCode%2062%20-%20Unique%20Paths.md) *(Medium)* — Grid path counting.
  - [LeetCode 63 - Unique Paths II](./LeetCode%2063%20-%20Unique%20Paths%20II.md) *(Medium)* — Grid paths with obstacles.
  - [LeetCode 64 - Minimum Path Sum](./LeetCode%2064%20-%20Minimum%20Path%20Sum.md) *(Medium)* — Grid min-cost path.
  - [LeetCode 120 - Triangle](./LeetCode%20120%20-%20Triangle.md) *(Medium)* — Bottom-up 1D DP from last row.
  - [LeetCode 174 - Dungeon Game](./LeetCode%20174%20-%20Dungeon%20Game.md) *(Hard)* — Reverse DP from princess `(m-1, n-1)` to `(0, 0)`.
  - [LeetCode 221 - Maximal Square](./LeetCode%20221%20-%20Maximal%20Square.md) *(Medium)* — `1 + min(top, left, top-left)`.
  - [LeetCode 85 - Maximal Rectangle](./LeetCode%2085%20-%20Maximal%20Rectangle.md) *(Hard)* — Row-wise histogram heights + monotonic stack.
  - [LeetCode 542 - 01 Matrix](./LeetCode%20542%20-%2001%20Matrix.md) *(Medium)* — 2-pass grid DP (top-left then bottom-right) or Multi-Source BFS.
  - [LeetCode 118 - Pascal’s Triangle](./LeetCode%20118%20-%20Pascal%E2%80%99s%20Triangle.md) *(Easy)* & [LeetCode 119 - Pascal’s Triangle II](./LeetCode%20119%20-%20Pascal%E2%80%99s%20Triangle%20II.md) *(Easy)* — Binomial recurrence.

---

### Pattern 5: Two-String Alignment DP
- **Core Idea:** `dp[i][j]` compares prefixes `s1[:i]` and `s2[:j]`.
- **Short Notes & Techniques by Variety:**
  - **Base Cases Matter:** In *Edit Distance* (LC 72), `dp[i][0] = i` and `dp[0][j] = j`. In *Regex Matching* (LC 10), `dp[0][j]` can be `True` for patterns like `"a*b*"` (`dp[0][j] = dp[0][j-2]` when `p[j-1] == '*'`)!
  - **Regex `*` vs. Wildcard `*`:** In LC 10, `*` matches 0 (`dp[i][j-2]`) or $\ge 1$ (`first_match and dp[i-1][j]`) of `p[j-2]`. In LC 44, `*` matches empty (`dp[i][j-1]`) or $\ge 1$ char (`dp[i-1][j]`).
- **Problems:**
  - [LeetCode 1143 - Longest Common Subsequence](./LeetCode%201143%20-%20Longest%20Common%20Subsequence.md) *(Medium)* — Foundational 2-string DP.
  - [LeetCode 72 - Edit Distance](./LeetCode%2072%20-%20Edit%20Distance.md) *(Medium)* — Wagner-Fischer insert/delete/replace.
  - [LeetCode 115 - Distinct Subsequences](./LeetCode%20115%20-%20Distinct%20Subsequences.md) *(Hard)* — Count ways `s` forms `t`.
  - [LeetCode 97 - Interleaving String](./LeetCode%2097%20-%20Interleaving%20String.md) *(Medium)* — Boolean prefix matching `s1[:i]` + `s2[:j]` = `s3[:i+j]`.
  - [LeetCode 10 - Regular Expression Matching](./LeetCode%2010%20-%20Regular%20Expression%20Matching.md) *(Hard)* — `.` and `*` (zero or more of preceding char).
  - [LeetCode 44 - Wildcard Matching](./LeetCode%2044%20-%20Wildcard%20Matching.md) *(Hard)* — `?` and `*` (matches any sequence).
  - [LeetCode 392 - Is Subsequence](./LeetCode%20392%20-%20Is%20Subsequence.md) *(Easy)* — Two pointers (or DP / follow-up binary search).

---

### Pattern 6: LIS, Subsequences & Job Scheduling
- **Core Idea:** `dp[i]` stores best subsequence ending at `i` (or Patience Sorting + Binary Search for $O(N \log N)$).
- **Short Notes & Techniques:**
  - **2D Envelope Trick (LC 354):** Sort by `(width ASC, height DESC)`! Sorting `height` descending for equal widths prevents two envelopes of the *same* width from both being picked in 1D LIS on `height`.
  - **Weighted Job Scheduling (LC 1235):** Sort by `end_time`. For job `i`, binary search `bisect_right(ends, start_i) - 1` for the latest non-overlapping job `p`, and set `dp[i] = max(dp[i-1], profit_i + dp[p])`.
- **Problems:**
  - [LeetCode 354 - Russian Doll Envelopes](./LeetCode%20354%20-%20Russian%20Doll%20Envelopes.md) *(Hard)* — Sort `(w asc, h desc)` + 1D LIS on `h`.
  - [LeetCode 368 - Largest Divisible Subset](./LeetCode%20368%20-%20Largest%20Divisible%20Subset.md) *(Medium)* — Sort + LIS divisibility + parent reconstruction.
  - [LeetCode 646 - Maximum Length of Pair Chain](./LeetCode%20646%20-%20Maximum%20Length%20of%20Pair%20Chain.md) *(Medium)* — LIS on intervals (or Greedy).
  - [LeetCode 435 - Non-overlapping Intervals](./LeetCode%20435%20-%20Non-overlapping%20Intervals.md) *(Medium)* — Interval scheduling DP/Greedy.
  - [LeetCode 1235 - Maximum Profit in Job Scheduling](./LeetCode%201235%20-%20Maximum%20Profit%20in%20Job%20Scheduling.md) *(Hard)* — Weighted interval scheduling + `bisect_right`.
  - [LeetCode 446 - Arithmetic Slices II (Subsequence)](./LeetCode%20446%20-%20Arithmetic%20Slices%20II%20%28Subsequence%29.md) *(Hard)* — `dp[i][diff]` hash map per index.
  - [LeetCode 403 - Frog Jump](./LeetCode%20403%20-%20Frog%20Jump.md) *(Hard)* — `stone -> set(valid_last_jumps)`.

---

### Pattern 7: Interval DP, Palindromes & Minimax Game Theory
- **Core Idea:** `dp[i][j]` solves subproblem on `[i..j]` by iterating length `L` from `2` to `N`.
- **Short Notes & Techniques:**
  - **Think "Last Action" (LC 312 Burst Balloons):** Bursting `k` *first* makes `[i..k-1]` and `[k+1..j]` dependent. Choosing `k` as the **last** balloon burst in `(i, j)` makes them completely independent, with neighbors `nums[i]` and `nums[j]`!
  - **Zero-Sum Game DP (LC 486):** `dp[l][r]` = current player's net score advantage over opponent: `max(nums[l] - dp[l+1][r], nums[r] - dp[l][r-1])`.
- **Problems:**
  - [LeetCode 5 - Longest Palindromic Substring](./LeetCode%205%20-%20Longest%20Palindromic%20Substring.md) *(Medium)* — Interval DP / Expand Around Center.
  - [LeetCode 647 - Palindromic Substrings](./LeetCode%20647%20-%20Palindromic%20Substrings.md) *(Medium)* — Expand Around Center / Interval DP.
  - [LeetCode 516 - Longest Palindromic Subsequence](./LeetCode%20516%20-%20Longest%20Palindromic%20Subsequence.md) *(Medium)* — Interval DP (`LCS(s, rev(s))`).
  - [LeetCode 131 - Palindrome Partitioning](./LeetCode%20131%20-%20Palindrome%20Partitioning.md) *(Medium)* & [LeetCode 132 - Palindrome Partitioning II](./LeetCode%20132%20-%20Palindrome%20Partitioning%20II.md) *(Hard)* — Precompute `is_pal[i][j]` + 1D min-cuts DP.
  - [LeetCode 312 - Burst Balloons](./LeetCode%20312%20-%20Burst%20Balloons.md) *(Hard)* — Interval DP choosing the *last* balloon `k` in `(l, r)`.
  - [LeetCode 241 - Different Ways to Add Parentheses](./LeetCode%20241%20-%20Different%20Ways%20to%20Add%20Parentheses.md) *(Medium)* — Split at each operator + memoize `(l, r)`.
  - [LeetCode 375 - Guess Number Higher or Lower II](./LeetCode%20375%20-%20Guess%20Number%20Higher%20or%20Lower%20II.md) *(Medium)* — Minimax interval DP `min_k(k + max(dp[i][k-1], dp[k+1][j]))`.
  - [LeetCode 486 - Predict the Winner](./LeetCode%20486%20-%20Predict%20the%20Winner.md) *(Medium)* — Relative score difference `max(nums[l] - dp[l+1][r], nums[r] - dp[l][r-1])`.
  - [LeetCode 553 - Optimal Division](./LeetCode%20553%20-%20Optimal%20Division.md) *(Medium)* — Interval DP vs. Greedy `a0 / (a1 / a2 / ...)`.

---

### Pattern 8: Tree DP, Partition, Bitwise & Math DP
- **Core Idea:** Postorder DP on trees returning `(rob, skip)` tuples, Catalan counts $G(n) = \sum G(i-1)G(n-i)$, and bit/algebraic recurrences.
- **Problems:**
  - [LeetCode 337 - House Robber III (DP on Trees)](./LeetCode%20337%20-%20House%20Robber%20III%20%28DP%20on%20Trees%29.md) *(Medium)* — Postorder returning `(rob_node, skip_node)`.
  - [LeetCode 124 - Binary Tree Maximum Path Sum](./LeetCode%20124%20-%20Binary%20Tree%20Maximum%20Path%20Sum.md) *(Hard)* — Tree DP inverted-V path.
  - [LeetCode 96 - Unique Binary Search Trees](./LeetCode%2096%20-%20Unique%20Binary%20Search%20Trees.md) *(Medium)* & [LeetCode 95 - Unique Binary Search Trees II](./LeetCode%2095%20-%20Unique%20Binary%20Search%20Trees%20II.md) *(Medium)* — Catalan DP.
  - [LeetCode 22 - Generate Parentheses](./LeetCode%2022%20-%20Generate%20Parentheses.md) *(Medium)* — Catalan DP / Backtracking.
  - [LeetCode 410 - Split Array Largest Sum](./LeetCode%20410%20-%20Split%20Array%20Largest%20Sum.md) *(Hard)* — 2D partition DP (vs. Binary Search on Answer).
  - [LeetCode 338 - Counting Bits](./LeetCode%20338%20-%20Counting%20Bits.md) *(Easy)* — `dp[i] = dp[i >> 1] + (i & 1)`.
  - [LeetCode 313 - Super Ugly Number](./LeetCode%20313%20-%20Super%20Ugly%20Number.md) *(Medium)* — Multi-pointer DP over prime multiples.
  - [LeetCode 396 - Rotate Function](./LeetCode%20396%20-%20Rotate%20Function.md) *(Medium)* — $O(1)$ algebraic transition `F(k) = F(k-1) + sum - n * A[n-k]`.
  - [LeetCode 466 - Count The Repetitions](./LeetCode%20466%20-%20Count%20The%20Repetitions.md) *(Hard)* — Pigeonhole cycle detection on string matching.

---

## 4. Quick-Reference Variety Matrix

| If You See... | Use This Technique | Key Detail |
| :--- | :--- | :--- |
| 0/1 Subset Sum | 1D Knapsack (backward `w`) | Avoids reusing same item twice |
| Coin combinations vs permutations | Unbounded Knapsack | `coins` outer = combos; `target` outer = perms |
| 2D Envelopes / Weighted Jobs | Sort + LIS / `bisect_right` | Sort `(w asc, h desc)` for 2D LIS |
| Burst Balloons / Palindromes | Interval DP (`L = 2..N`) | Split on **last** action `k` |

---

## 5. Cross-Chapter Bridges & Tradeoffs
- **DP vs. Greedy:** Greedy ([13. Greedy](../13.%20Greedy/pattern.md)) works when a local choice never needs undoing (e.g., LC 55, LC 435); DP is required when weights/values create trade-offs (e.g., LC 1235 vs LC 435).