# Chapter 10: Backtracking — Pattern Guide

> **Navigation:** [← Heap & Priority Queue](../09.%20Heap%20%26%20Priority%20Queue/pattern.md) | [Coding Home](../README.md) | [Masterclass Index](../Coding%20-%20LeetCode%20Masterclass%20Index.md) | [Next: Graphs →](../11.%20Graphs/pattern.md)

---

## 1. Core Intuition & Complexity Cheat Sheet

Backtracking is **systematic depth-first search over a decision tree**, following the `choose → explore → unchoose` lifecycle. Whenever a problem asks for **all** valid configurations (subsets, permutations, combinations, partitions, board placements) and input sizes are small ($N \le 20$), Backtracking + Pruning is the canonical engine.

| Variety | Branching Structure | Complexity | Key Deduplication Trick |
| :--- | :--- | :--- | :--- |
| Subsets / Combinations | `start` index (`i + 1` or `i`) | $O(2^N \cdot N)$ | Sort + `i > start and nums[i] == nums[i-1]` |
| Permutations | `used[i]` or `Counter` | $O(N! \cdot N)$ | Sort + `not used[i-1]` (or `Counter` keys) |
| String Partitioning | Cut `s[start : end + 1]` | $O(2^N \cdot N)$ | Precompute `is_pal[l][r]` or `@lru_cache` |
| Grid DFS / CSP | 4-dirs / Row-by-row | $O(4^L)$ / $O(N!)$ | In-place mark `#` / Bitmasks |
| State-Space K-Partition | Assign item to bucket `0..K-1` | $O(K^N)$ | Sort descending + `if buckets[j] == 0: break` |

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

## 3. Sub-Patterns, Short Notes, Techniques & Chapter Problems

### Pattern 1: Subsets & Combinations (With Sibling Deduplication)
- **Core Idea:** Advance a `start` index so each element is considered in a fixed canonical order.
- **Short Notes & Techniques by Variety:**
  - **Sibling vs. Depth Deduplication:** Sort `nums` first. Skip `if i > start and nums[i] == nums[i - 1]: continue`. Why `i > start`? Because `i == start` is the *first* time we pick that value at this depth (allowed, e.g. `[2, 2]`), whereas `i > start` picks the same value as a *sibling* branch at the same depth (duplicate!).
  - **Unbounded vs. Bounded Reuse:** Pass `i` for unlimited reuse (LC 39); pass `i + 1` for single use (LC 40, LC 78). Always sort `candidates` in LC 39 and `break` early when `candidates[i] > remaining`!
  - **Unsorted Order-Preserving Subsequences (LC 491):** You cannot sort `nums`, so use a **local `used = set()` inside each recursion call** to skip duplicate values at the same tree level.
  - **Remaining-Count Pruning (LC 77):** In $\binom{n}{k}$, stop loop when `n - i + 1 < k - len(path)` (not enough numbers left to reach size $K$).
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

---

### Pattern 2: Permutations & Frequency-Map Generation
- **Core Idea:** Every element can be picked at any position, tracked via `used[i]`, in-place swap, or a `Counter` of remaining frequencies.
- **Short Notes & Techniques by Variety:**
  - **Duplicate Permutations (LC 47):** Either (a) iterate over keys of `Counter(nums)` (each distinct key is tried once per position — zero duplicate branches!), or (b) sort + `if i > 0 and nums[i] == nums[i-1] and not used[i-1]: continue`.
  - **Parenthesis Prefix Invariant (LC 22):** Only add `'('` if `open_cnt < n`; only add `')'` if `close_cnt < open_cnt`. Guarantees every leaf is valid without post-filtering!
  - **Cantor's Diagonalization (LC 1980):** Instead of backtracking, flip the $i$-th bit of `nums[i]` (`'1' if nums[i][i] == '0' else '0'`) to construct a missing binary string in **$O(N)$**!
- **Problems:**
  - [LeetCode 46 - Permutations](./LeetCode%2046%20-%20Permutations.md) *(Medium)* — `used` boolean array or in-place swap.
  - [LeetCode 47 - Permutations II](./LeetCode%2047%20-%20Permutations%20II.md) *(Medium)* — Sort + `if i > 0 and nums[i] == nums[i-1] and not used[i-1]: continue`.
  - [LeetCode 1079 - Letter Tile Possibilities](./LeetCode%201079%20-%20Letter%20Tile%20Possibilities.md) *(Medium)* — Frequency-map backtracking.
  - [LeetCode 17 - Letter Combinations of a Phone Number](./LeetCode%2017%20-%20Letter%20Combinations%20of%20a%20Phone%20Number.md) *(Medium)* — Cartesian product over digit-to-letter map.
  - [LeetCode 22 - Generate Parentheses](./LeetCode%2022%20-%20Generate%20Parentheses.md) *(Medium)* — Prefix invariant: `open < n` and `close < open`.
  - [LeetCode 89 - Gray Code](./LeetCode%2089%20-%20Gray%20Code.md) *(Medium)* — Hypercube traversal / `i ^ (i >> 1)`.
  - [LeetCode 401 - Binary Watch](./LeetCode%20401%20-%20Binary%20Watch.md) *(Easy)* — Exhaustive LED bit-count search.
  - [LeetCode 1980 - Find Unique Binary String](./LeetCode%201980%20-%20Find%20Unique%20Binary%20String.md) *(Medium)* — Backtracking vs. $O(N)$ Cantor's Diagonalization.

---

### Pattern 3: String Partitioning, Tree Paths & Expression Building
- **Core Idea:** Cut at every valid prefix `s[start : end + 1]` and recurse on `end + 1`.
- **Short Notes & Techniques by Variety:**
  - **Operator Precedence in Backtracking (LC 282):** When inserting `*` after `prev_val`, undo the previous addition/subtraction: `new_eval = curr_eval - prev_val + (prev_val * cur_num)`, and pass `prev_val * cur_num` as the new `prev_val`! Also forbid multi-digit numbers with leading `'0'` (`if i > start and num[start] == '0': break`).
  - **IP Octets (LC 93):** Prune early if `len(s) - start > 3 * (4 - len(path))` or `< 4 - len(path)`. Check `0 <= int(seg) <= 255` and `(len(seg) == 1 or seg[0] != '0')`.
  - **Minimal Invalid Parens Removal (LC 301):** Pre-count exact excess `rem_l` and `rem_r` in one pass, then backtrack deleting only up to `rem_l` `'('`s and `rem_r` `')'`s with sibling dedup (`i > start and s[i] == s[i-1]`).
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

---

### Pattern 4: 2D Grid DFS & Constraint Satisfaction (CSP / Bitmask)
- **Core Idea:** Mark grid cells visited in-place (`board[r][c] = '#'`) and restore on backtrack. Track board constraints in $O(1)$ using sets or **bitmasks**.
- **Short Notes & Techniques by Variety:**
  - **Word Search II (LC 212):** Build a **Trie** of `words` (not individual DFS per word!). Prune matched leaf nodes (`if not child_node.children: del parent.children[ch]`) so already-found words are never re-explored!
  - **N-Queens Diagonals & Bitmasks (LC 51, LC 52):** Main diagonal has constant `r - c`; anti-diagonal has constant `r + c`. In bitmask N-Queens, `avail = ((1 << n) - 1) & ~(cols | d1 | d2)`, pick lowest set bit `p = avail & -avail`, and recurse with `(cols | p, (d1 | p) << 1, (d2 | p) >> 1)`!
  - **Sudoku CSP (LC 37):** Use 9-bit masks for `rows[r]`, `cols[c]`, `boxes[(r//3)*3 + c//3]`. Choosing the empty cell with the **fewest valid candidates (MRV heuristic)** speeds up backtracking by $10\times$–$100\times$.
- **Problems:**
  - [LeetCode 79 - Word Search](./LeetCode%2079%20-%20Word%20Search.md) *(Medium)* — Grid DFS with in-place marking.
  - [LeetCode 212 - Word Search II](./LeetCode%20212%20-%20Word%20Search%20II.md) *(Hard)* — Grid DFS + Trie + leaf pruning.
  - [LeetCode 980 - Unique Paths III](./LeetCode%20980%20-%20Unique%20Paths%20III.md) *(Hard)* — Hamiltonian path counting all empty cells visited.
  - [LeetCode 51 - N-Queens](./LeetCode%2051%20-%20N-Queens.md) *(Hard)* — Diagonal invariants `r - c` and `r + c`.
  - [LeetCode 52 - N-Queens II](./LeetCode%2052%20-%20N-Queens%20II.md) *(Hard)* — Bitmask-accelerated N-Queens.
  - [LeetCode 37 - Sudoku Solver](./LeetCode%2037%20-%20Sudoku%20Solver.md) *(Hard)* — CSP with bitmask/MRV pruning.

---

### Pattern 5: State-Space Search, Symmetry Pruning & Memoization
- **Core Idea:** Prune symmetric branches so equivalent permutations of choices are explored only once.
- **Short Notes & Techniques by Variety:**
  - **3-Rule K-Partition Pruning (LC 698):** (1) `nums.sort(reverse=True)` (largest items fail fast!), (2) skip duplicate bucket sums (`if buckets[j] in seen_bucket_sums: continue`), (3) **`if buckets[j] == 0: break`** (if placing `nums[i]` into an empty bucket fails, placing it into any subsequent empty bucket is identical!).
  - **Debt Settling (LC 465):** Filter out `0` balances; only pair `debt[idx]` with `debt[j]` of **opposite sign** (`debt[idx] * debt[j] < 0`), and skip duplicate `debt[j]` values.
- **Problems:**
  - [LeetCode 698 - Partition to K Equal Sum Subsets](./LeetCode%20698%20-%20Partition%20to%20K%20Equal%20Sum%20Subsets.md) *(Medium)* — Sort descending + skip duplicate bucket sums + break on empty bucket.
  - [LeetCode 465 - Optimal Account Balancing](./LeetCode%20465%20-%20Optimal%20Account%20Balancing.md) *(Hard)* — Net-balance debt settling between opposite signs.
  - [LeetCode 679 - 24 Game](./LeetCode%20679%20-%2024%20Game.md) *(Hard)* — Pairwise reduction from 4 numbers down to 1.
  - [LeetCode 494 - Target Sum](./LeetCode%20494%20-%20Target%20Sum.md) *(Medium)* — Memoized DFS (or 0/1 Knapsack DP).
  - [LeetCode 638 - Shopping Offers](./LeetCode%20638%20-%20Shopping%20Offers.md) *(Medium)* — Memoized DFS over `tuple(needs)`.
  - [LeetCode 756 - Pyramid Transition Matrix](./LeetCode%20756%20-%20Pyramid%20Transition%20Matrix.md) *(Medium)* — Row-by-row DFS with memoization.
  - [LeetCode 1601 - Maximum Number of Achievable Transfer Requests](./LeetCode%201601%20-%20Maximum%20Number%20of%20Achievable%20Transfer%20Requests.md) *(Hard)* — Subset search checking zero net-degree invariant.

---

## 4. Quick-Reference Variety Matrix

| If You See... | Use This Technique | Key Pruning Rule |
| :--- | :--- | :--- |
| Subsets / Combinations w/ dupes | Sort + `start` index | `if i > start and nums[i] == nums[i-1]: continue` |
| Permutations w/ dupes | `Counter` keys or `used` array | `not used[i-1]` check |
| Many words in grid | Grid DFS + Trie | Prune matched Trie leaves |
| Partition into $K$ equal buckets | Sort desc + bucket DFS | `if buckets[j] == 0: break` |

---

## 5. Cross-Chapter Bridges & Tradeoffs
- **Backtracking vs. Dynamic Programming:** When you only need the **count or min/max** (not the actual paths), memoized backtracking turns into [12. Dynamic Programming](../12.%20Dynamic%20Programming/pattern.md) (e.g., LC 494, LC 139 vs LC 140).