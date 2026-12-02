# Chapter 01: Arrays & Hashing — Pattern Guide

> **Navigation:** [Coding Home](../README.md) | [Masterclass Index](../Coding%20-%20LeetCode%20Masterclass%20Index.md) | [Next: Two Pointers →](../02.%20Two%20Pointers/pattern.md)

---

## 1. Core Intuition & When to Reach for This Chapter

Arrays & Hashing is the **foundation of $O(N)$ interview problem solving**. Whenever a brute-force solution inspects all pairs $(i, j)$ in $O(N^2)$ or repeatedly scans an array for membership/counts, hashing trades $O(N)$ space for $O(1)$ average lookup, while structural array tricks (prefix/suffix products, cyclic sort, in-place matrix transforms) eliminate extra passes or space altogether.

**Reach for Arrays & Hashing when you see:**
- *"Find a pair / subarray / duplicate / missing value"* in an **unsorted** array.
- *"Group or compare items by frequency / anagram / canonical key"*.
- *"Compute something for every index excluding itself"* or *"subarray sum equals $K$ (with negatives)"*.
- *"In-place $O(1)$ space on an array of values in $[1, N]$ or an $N \times N$ matrix"*.

---

## 2. Pattern Ideation & Decision Flowchart

```mermaid
flowchart TD
    A["Arrays & Hashing Problem"] --> B{"Need fast lookup or<br/>grouping?"}
    B -- "Pair / complement / seen" --> P1["Pattern 1: Hash Map / Set Lookup"]
    B -- "Group by equivalence" --> P2["Pattern 2: Canonical Key & Frequency Counting"]
    B -- "Subarray sum = K (with negatives)" --> P3["Pattern 3: Prefix / Suffix Accumulation + HashMap"]
    A --> C{"Values in [1..N] or<br/>2D Matrix?"}
    C -- "Missing/duplicate in [1..N], O(1) space" --> P4["Pattern 4: In-Place Index-as-Hash (Cyclic Sort)"]
    C -- "2D Grid rotation / spiral / Sudoku" --> P5["Pattern 5: Matrix Coordinate & Boundary Simulation"]
    A --> D{"Intervals, Top-K,<br/>or Custom Order?"}
    D -- "Overlapping intervals" --> P6["Pattern 6: Sorting & Interval Sweep"]
    D -- "Top-K / Design O(1) / Serialization" --> P7["Pattern 7: Bucket Sort & Structure Design"]
```

---

## 3. Sub-Patterns, Templates & Chapter Problems

### Pattern 1: Hash Map Complement & Set Membership
- **Core Idea:** Store visited elements (`seen`) as you scan left-to-right. Query `target - x` or membership in $O(1)$ instead of scanning forward in $O(N)$. For sequence length problems, only start counting from sequence heads (`x - 1 not in s`).
- **Trigger Signals:** *"Two numbers sum to target"*, *"contains duplicate"*, *"longest consecutive sequence"*.
- **Template:**
  ```python
  seen = {}
  for i, x in enumerate(nums):
      if target - x in seen:
          return [seen[target - x], i]
      seen[x] = i
  ```
- **Problems:**
  - [LeetCode 1 - Two Sum](./LeetCode%201%20-%20Two%20Sum.md) *(Easy)* — One-pass complement lookup.
  - [LeetCode 217 - Contains Duplicate](./LeetCode%20217%20-%20Contains%20Duplicate.md) *(Easy)* — Hash set membership with early exit.
  - [LeetCode 128 - Longest Consecutive Sequence](./LeetCode%20128%20-%20Longest%20Consecutive%20Sequence.md) *(Medium)* — Sequence-start detection (`x - 1 not in num_set`) for $O(N)$ time.

### Pattern 2: Canonical Key & Frequency Counting
- **Core Idea:** Map equivalent objects (like anagrams) to an invariant **canonical key** (a 26-element count tuple or sorted string) so they collide in the same hash bucket.
- **Trigger Signals:** *"Anagram"*, *"group strings with same character counts"*, *"top K frequent"*.
- **Problems:**
  - [LeetCode 242 - Valid Anagram](./LeetCode%20242%20-%20Valid%20Anagram.md) *(Easy)* — Fixed 26-char frequency array.
  - [LeetCode 49 - Group Anagrams](./LeetCode%2049%20-%20Group%20Anagrams.md) *(Medium)* — Canonical tuple/sorted key grouping.
  - [LeetCode 347 - Top K Frequent Elements](./LeetCode%20347%20-%20Top%20K%20Frequent%20Elements.md) *(Medium)* — Frequency map + $O(N)$ bucket sort by frequency.

### Pattern 3: Prefix / Suffix Accumulation (+ Hash Map)
- **Core Idea:** Precompute cumulative sums or products. Because $\text{sum}(i..j) = P[j] - P[i-1]$, finding a subarray with sum $K$ reduces to counting how many times $P[j] - K$ appeared earlier. For products without division, combine a left-to-right prefix pass and right-to-left suffix pass.
- **Trigger Signals:** *"Subarray sum equals $K$"* (especially with **negative numbers**, where Sliding Window fails), *"product except self without division"*.
- **Template:**
  ```python
  prefix_counts = {0: 1}
  curr = ans = 0
  for x in nums:
      curr += x
      ans += prefix_counts.get(curr - k, 0)
      prefix_counts[curr] = prefix_counts.get(curr, 0) + 1
  ```
- **Problems:**
  - [LeetCode 560 - Subarray Sum Equals K](./LeetCode%20560%20-%20Subarray%20Sum%20Equals%20K.md) *(Medium)* — Prefix sum + frequency map (handles negatives).
  - [LeetCode 238 - Product of Array Except Self](./LeetCode%20238%20-%20Product%20of%20Array%20Except%20Self.md) *(Medium)* — Prefix & suffix product in $O(1)$ extra space.

### Pattern 4: In-Place Index-as-Hash (Cyclic Sort)
- **Core Idea:** When values lie in $[1, N]$, the array's own indices $0 \dots N-1$ can act as the hash table. Place each valid value $v$ at index $v - 1$ via swaps; the first index $i$ where `nums[i] != i + 1` reveals the missing positive.
- **Trigger Signals:** *"Find missing/duplicate positive integer in $O(N)$ time and $O(1)$ space"*.
- **Problems:**
  - [LeetCode 41 - First Missing Positive](./LeetCode%2041%20-%20First%20Missing%20Positive.md) *(Hard)* — Cyclic placement of values $1 \le v \le N$.

### Pattern 5: Matrix Coordinate & Boundary Simulation
- **Core Idea:** Decompose 2D transformations into simple 1D/algebraic primitives (e.g., 90° clockwise rotation = Transpose + Reverse Rows), shrink 4 boundary pointers (`top, bottom, left, right`) for spiral traversals, or hash box coordinates `(r // 3, c // 3)` for Sudoku.
- **Trigger Signals:** *"Rotate matrix in-place"*, *"spiral order"*, *"validate $9 \times 9$ grid"*.
- **Problems:**
  - [LeetCode 36 - Valid Sudoku](./LeetCode%2036%20-%20Valid%20Sudoku.md) *(Medium)* — Row/Col/Box `(r // 3, c // 3)` set or bitmask hashing.
  - [LeetCode 48 - Rotate Image](./LeetCode%2048%20-%20Rotate%20Image.md) *(Medium)* — Transpose + row reversal.
  - [LeetCode 54 - Spiral Matrix](./LeetCode%2054%20-%20Spiral%20Matrix.md) *(Medium)* — Shrinking 4-wall boundary simulation.

### Pattern 6: Sorting, Two-Pointer Reduction & Interval Sweep
- **Core Idea:** Sorting turns chaotic comparisons into monotonic scans. Sort intervals by start time to merge overlaps, or split intervals into chronological `(+1, -1)` events (or use a min-heap of end times) to count peak concurrency.
- **Trigger Signals:** *"Merge overlapping intervals"*, *"minimum meeting rooms"*, *"3Sum"*, *"custom log ordering"*.
- **Problems:**
  - [LeetCode 15 - 3Sum](./LeetCode%2015%20-%203Sum.md) *(Medium)* — Sort + fix one element + two-pointer sweep with duplicate skipping.
  - [LeetCode 56 - Merge Intervals](./LeetCode%2056%20-%20Merge%20Intervals.md) *(Medium)* — Sort by start time + greedy overlap merge.
  - [LeetCode 253 - Meeting Rooms II](./LeetCode%20253%20-%20Meeting%20Rooms%20II.md) *(Medium)* — Chronological event sweep / min-heap of end times.
  - [LeetCode 937 - Reorder Data in Log Files](./LeetCode%20937%20-%20Reorder%20Data%20in%20Log%20Files.md) *(Medium)* — Stable custom tuple sort key.

### Pattern 7: Serialization, Simulation & $O(1)$ Data Structure Design
- **Core Idea:** Combine a dynamic array (for $O(1)$ random indexing) with a hash map `val -> idx` (for $O(1)$ lookup & swap-with-last deletion), or use length-prefixed framing (`"5#hello"`) so any arbitrary character can appear inside serialized strings.
- **Trigger Signals:** *"Insert, Delete, GetRandom in $O(1)$"*, *"encode/decode arbitrary strings"*, *"greedy line packing"*.
- **Problems:**
  - [LeetCode 380 - Insert Delete GetRandom O(1)](./LeetCode%20380%20-%20Insert%20Delete%20GetRandom%20O%281%29.md) *(Medium)* — Array + `val -> index` map with swap-with-tail removal.
  - [LeetCode 271 - Encode and Decode Strings](./LeetCode%20271%20-%20Encode%20and%20Decode%20Strings.md) *(Medium)* — Length-prefixed framing (`len#payload`).
  - [LeetCode 68 - Text Justification](./LeetCode%2068%20-%20Text%20Justification.md) *(Hard)* — Greedy line packing & remainder space distribution.

---

## 4. Cross-Chapter Bridges & Tradeoffs
- **Prefix Sum + HashMap vs. Sliding Window:** Use Sliding Window when all numbers are **non-negative** (monotonicity holds); switch to **Prefix Sum + HashMap** (LC 560) when **negative numbers** exist.
- **Bucket Sort vs. Heap:** For *Top K Frequent* (LC 347), Bucket Sort gives $O(N)$ worst-case time, whereas a Min-Heap in [09. Heap & Priority Queue](../09.%20Heap%20%26%20Priority%20Queue/pattern.md) uses $O(N \log K)$ and handles streaming data better.
