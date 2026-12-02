# Chapter 10: Backtracking — Pattern Guide

> **Navigation:** [← Heap & Priority Queue](../09.%20Heap%20%26%20Priority%20Queue/pattern.md) | [Coding Home](../README.md) | [Masterclass Index](../Coding%20-%20LeetCode%20Masterclass%20Index.md) | [Next: Graphs →](../11.%20Graphs/pattern.md)

---

## 1. Core Intuition & When to Reach for This Chapter

Backtracking is **systematic depth-first search over a decision tree**, following the `choose → explore → unchoose` lifecycle. Whenever a problem asks for **all** valid configurations (subsets, permutations, combinations, partitions, board placements) and input sizes are small ($N \le 20$), Backtracking + Pruning is the canonical engine.

---

## 2. Pattern Ideation & Decision Flowchart

```mermaid
flowchart TD
    A["Backtracking Problem"] --> B{"Order matters or<br/>subsets / combinations?"}
    B -- "Subsets / Combinations (start index)" --> P1["Pattern 1: Subsets & Combinations (+ Sibling Dedup)"]
    B -- "Permutations (order matters)" --> P2["Pattern 2: Permutations & Frequency Dedup"]
    A --> C{"Splitting a string<br/>into valid segments?"}
    C -- "Yes" --> P3["Pattern 3: String Partitioning & Expression Parsing"]
    A --> D{"2D Grid DFS or<br/>N-Queens / Sudoku CSP?"}
    D -- "Yes" --> P4["Pattern 4: Grid DFS & Constraint Satisfaction (CSP)"]
    A --> E{"State reduction, K-partition,<br/>or Memoized Search?"}
    E -- "Yes" --> P5["Pattern 5: State-Space Search, Pruning & Memoization"]
```

---

## 3. Sub-Patterns, Templates & Chapter Problems

### Pattern 1: Subsets & Combinations (With Sibling Deduplication)
- **Core Idea:** Advance a `start` index so each element is considered in a fixed canonical order. When duplicates exist, **sort first** and skip siblings (`if i > start and nums[i] == nums[i-1]: continue`). For unbounded reuse (LC 39), pass `i` instead of `i + 1`.
- **Template:**
  ```python
  nums.sort()
  def backtrack(start, path):
      res.append(path[:])
      for i in range(start, len(nums)):
          if i > start and nums[i] == nums[i - 1]:
              continue
          path.append(nums[i])
          backtrack(i + 1, path)
          path.pop()
  ```
- **Problems:**
  - [LeetCode 78 - Subsets](./LeetCode%2078%20-%20Subsets.md) *(Medium)* — Power set $2^N$.
  - [LeetCode 90 - Subsets II](./LeetCode%2090%20-%20Subsets%20II.md) *(Medium)* — Sort + sibling dedup.
  - [LeetCode 77 - Combinations](./LeetCode%2077%20-%20Combinations.md) *(Medium)* — $\binom{n}{k}$ with remaining-count pruning.
  - [LeetCode 39 - Combination Sum](./LeetCode%2039%20-%20Combination%20Sum.md) *(Medium)* — Unbounded reuse (`backtrack(i, ...)`).
  - [LeetCode 40 - Combination Sum II](./LeetCode%2040%20-%20Combination%20Sum%20II.md) *(Medium)* — Bounded reuse + sibling dedup.
  - [LeetCode 216 - Combination Sum III](./LeetCode%20216%20-%20Combination%20Sum%20III.md) *(Medium)* — Digits `1..9` with size $K$ & sum $N$.
  - [LeetCode 491 - Non-decreasing Subsequences](./LeetCode%20491%20-%20Non-decreasing%20Subsequences.md) *(Medium)* — Cannot sort, so deduplicate via a **local `used` set per recursion frame**.

### Pattern 2: Permutations & Frequency-Map Generation
- **Core Idea:** Every element can be picked at any position, tracked via `used[i]`, in-place swap, or a `Counter` of remaining frequencies (which automatically prevents duplicate permutations!).
- **Problems:**
  - [LeetCode 46 - Permutations](./LeetCode%2046%20-%20Permutations.md) *(Medium)* — `used` boolean array or in-place swap.
  - [LeetCode 47 - Permutations II](./LeetCode%2047%20-%20Permutations%20II.md) *(Medium)* — Sort + `if i > 0 and nums[i] == nums[i-1] and not used[i-1]: continue`.
  - [LeetCode 1079 - Letter Tile Possibilities](./LeetCode%201079%20-%20Letter%20Tile%20Possibilities.md) *(Medium)* — Frequency-map backtracking.
  - [LeetCode 17 - Letter Combinations of a Phone Number](./LeetCode%2017%20-%20Letter%20Combinations%20of%20a%20Phone%20Number.md) *(Medium)* — Cartesian product over digit-to-letter map.
  - [LeetCode 22 - Generate Parentheses](./LeetCode%2022%20-%20Generate%20Parentheses.md) *(Medium)* — Prefix invariant: `open < n` and `close < open`.
  - [LeetCode 89 - Gray Code](./LeetCode%2089%20-%20Gray%20Code.md) *(Medium)* — Hypercube traversal / `i ^ (i >> 1)`.
  - [LeetCode 401 - Binary Watch](./LeetCode%20401%20-%20Binary%20Watch.md) *(Easy)* — Exhaustive LED bit-count search.
  - [LeetCode 1980 - Find Unique Binary String](./LeetCode%201980%20-%20Find%20Unique%20Binary%20String.md) *(Medium)* — Backtracking vs. $O(N)$ Cantor's Diagonalization.

### Pattern 3: String Partitioning, Tree Paths & Expression Building
- **Core Idea:** Cut at every valid prefix `s[start : end + 1]` and recurse on `end + 1`. Precompute DP tables (e.g., `is_pal[l][r]`) or cache suffixes (`memo[start]`) to prune repeated work.
- **Problems:**
  - [LeetCode 131 - Palindrome Partitioning](./LeetCode%20131%20-%20Palindrome%20Partitioning.md) *(Medium)* — Precomputed palindrome DP + partition DFS.
  - [LeetCode 140 - Word Break II](./LeetCode%20140%20-%20Word%20Break%20II.md) *(Hard)* — Top-down memoized DFS returning sentence lists.
  - [LeetCode 93 - Restore IP Addresses](./LeetCode%2093%20-%20Restore%20IP%20Addresses.md) *(Medium)* — 4 octets in `[0, 255]` with no leading zeros.
  - [LeetCode 816 - Ambiguous Coordinates](./LeetCode%20816%20-%20Ambiguous%20Coordinates.md) *(Medium)* — Comma split + decimal validity rules.
  - [LeetCode 282 - Expression Add Operators](./LeetCode%20282%20-%20Expression%20Add%20Operators.md) *(Hard)* — Track `prev_operand` to undo `+`/`-` for `*` precedence.
  - [LeetCode 301 - Remove Invalid Parentheses](./LeetCode%20301%20-%20Remove%20Invalid%20Parentheses.md) *(Hard)* — Precompute exact `(rem_left, rem_right)` + sibling dedup.
  - [LeetCode 113 - Path Sum II](./LeetCode%20113%20-%20Path%20Sum%20II.md) *(Medium)* — Tree root-to-leaf path backtracking.
  - [LeetCode 257 - Binary Tree Paths](./LeetCode%20257%20-%20Binary%20Tree%20Paths.md) *(Easy)* — Root-to-leaf string paths.
  - [LeetCode 95 - Unique Binary Search Trees II](./LeetCode%2095%20-%20Unique%20Binary%20Search%20Trees%20II.md) *(Medium)* — Divide & Conquer subtree combinations.

### Pattern 4: 2D Grid DFS & Constraint Satisfaction (CSP / Bitmask)
- **Core Idea:** Mark grid cells visited in-place (`board[r][c] = '#'`) and restore on backtrack. For N-Queens / Sudoku, track row, column, and diagonal (`r - c`, `r + c`) constraints in $O(1)$ using sets or **bitmasks**. Pair grid DFS with a **Trie** (LC 212) to search thousands of words simultaneously.
- **Problems:**
  - [LeetCode 79 - Word Search](./LeetCode%2079%20-%20Word%20Search.md) *(Medium)* — Grid DFS with in-place marking.
  - [LeetCode 212 - Word Search II](./LeetCode%20212%20-%20Word%20Search%20II.md) *(Hard)* — Grid DFS + Trie + leaf pruning.
  - [LeetCode 980 - Unique Paths III](./LeetCode%20980%20-%20Unique%20Paths%20III.md) *(Hard)* — Hamiltonian path counting all empty cells visited.
  - [LeetCode 51 - N-Queens](./LeetCode%2051%20-%20N-Queens.md) *(Hard)* — Diagonal invariants `r - c` and `r + c`.
  - [LeetCode 52 - N-Queens II](./LeetCode%2052%20-%20N-Queens%20II.md) *(Hard)* — Bitmask-accelerated N-Queens.
  - [LeetCode 37 - Sudoku Solver](./LeetCode%2037%20-%20Sudoku%20Solver.md) *(Hard)* — CSP with bitmask/MRV pruning.

### Pattern 5: State-Space Search, Symmetry Pruning & Memoization
- **Core Idea:** Prune symmetric branches (skip equal bucket sums, sort descending to fail fast, or settle only opposite-sign balances). Add `@lru_cache` when states repeat.
- **Problems:**
  - [LeetCode 698 - Partition to K Equal Sum Subsets](./LeetCode%20698%20-%20Partition%20to%20K%20Equal%20Sum%20Subsets.md) *(Medium)* — Sort descending + skip duplicate bucket sums + break on empty bucket.
  - [LeetCode 465 - Optimal Account Balancing](./LeetCode%20465%20-%20Optimal%20Account%20Balancing.md) *(Hard)* — Net-balance debt settling between opposite signs.
  - [LeetCode 679 - 24 Game](./LeetCode%20679%20-%2024%20Game.md) *(Hard)* — Pairwise reduction from 4 numbers down to 1.
  - [LeetCode 494 - Target Sum](./LeetCode%20494%20-%20Target%20Sum.md) *(Medium)* — Memoized DFS (or 0/1 Knapsack DP).
  - [LeetCode 638 - Shopping Offers](./LeetCode%20638%20-%20Shopping%20Offers.md) *(Medium)* — Memoized DFS over `tuple(needs)`.
  - [LeetCode 756 - Pyramid Transition Matrix](./LeetCode%20756%20-%20Pyramid%20Transition%20Matrix.md) *(Medium)* — Row-by-row DFS with memoization.
  - [LeetCode 1601 - Maximum Number of Achievable Transfer Requests](./LeetCode%201601%20-%20Maximum%20Number%20of%20Achievable%20Transfer%20Requests.md) *(Hard)* — Subset search checking zero net-degree invariant.

---

## 4. Cross-Chapter Bridges & Tradeoffs
- **Backtracking vs. Dynamic Programming:** When you only need the **count or min/max** (not the actual paths), memoized backtracking turns into [12. Dynamic Programming](../12.%20Dynamic%20Programming/pattern.md) (e.g., LC 494, LC 139 vs LC 140).
