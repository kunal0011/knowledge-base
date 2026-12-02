# Chapter 02: Two Pointers — Pattern Guide

> **Navigation:** [← Arrays & Hashing](../01.%20Arrays%20%26%20Hashing/pattern.md) | [Coding Home](../README.md) | [Masterclass Index](../Coding%20-%20LeetCode%20Masterclass%20Index.md) | [Next: Sliding Window →](../03.%20Sliding%20Window/pattern.md)

---

## 1. Core Intuition & When to Reach for This Chapter

Two Pointers eliminates nested $O(N^2)$ loops by maintaining **two indices that move monotonically** through a sequence—either converging from both ends, chasing each other in the same direction (read/write or fast/slow), or merging two sorted arrays from the back. Because each pointer moves at most $N$ steps, total work drops to $O(N)$ with $O(1)$ extra space.

**Reach for Two Pointers when you see:**
- A **sorted** array (or one you are allowed to sort) asking for pairs, triplets, or closest elements.
- **In-place** array/string modification (partitioning, deduplication, compression, merging).
- **Palindrome** verification or **cycle detection** in a functional array graph.

---

## 2. Pattern Ideation & Decision Flowchart

```mermaid
flowchart TD
    A["Two Pointers Problem"] --> B{"Direction of<br/>Pointer Motion?"}
    B -- "Opposite ends (l -> <- r)" --> P1["Pattern 1: Inward-Converging Pointers"]
    B -- "In-place array rewrite / split" --> P2["Pattern 2: Fast/Read & Slow/Write or 3-Way Partition"]
    B -- "Two arrays or Prefix + Suffix" --> P3["Pattern 3: Reverse Merge / Prefix-Suffix Sweep"]
    B -- "Graph/jump in array indices" --> P4["Pattern 4: Floyd's Fast & Slow Cycle Detection"]
    B -- "Fixed window / greedy sweep" --> P5["Pattern 5: Windowed / Monotonic Boundary Pointers"]
```

---

## 3. Sub-Patterns, Templates & Chapter Problems

### Pattern 1: Inward-Converging Pointers (`left < right`)
- **Core Idea:** On a sorted array (or symmetric string), place `l = 0, r = n - 1`. If `curr < target`, advancing `l` strictly increases `curr`; if `curr > target`, decrementing `r` strictly decreases `curr`.
- **Trigger Signals:** *"Sorted array two sum"*, *"palindrome"*, *"triangle inequality $a + b > c$"*, *"k-sum pairs"*.
- **Template:**
  ```python
  l, r = 0, len(nums) - 1
  while l < r:
      s = nums[l] + nums[r]
      if s == target:
          return [l, r]
      elif s < target:
          l += 1
      else:
          r -= 1
  ```
- **Problems:**
  - [LeetCode 125 - Valid Palindrome](./LeetCode%20125%20-%20Valid%20Palindrome.md) *(Easy)* — Skip non-alphanumeric chars while converging.
  - [LeetCode 167 - Two Sum II - Input Array Is Sorted](./LeetCode%20167%20-%20Two%20Sum%20II%20-%20Input%20Array%20Is%20Sorted.md) *(Medium)* — Classic sorted 2-sum.
  - [LeetCode 633 - Sum of Square Numbers](./LeetCode%20633%20-%20Sum%20of%20Square%20Numbers.md) *(Medium)* — Search $a^2 + b^2 = c$ in $[0, \lfloor\sqrt{c}\rfloor]$.
  - [LeetCode 611 - Valid Triangle Number](./LeetCode%20611%20-%20Valid%20Triangle%20Number.md) *(Medium)* — Fix largest side $c$, count pairs with $a + b > c$ in $O(N)$ per $c$.
  - [LeetCode 923 - 3Sum With Multiplicity](./LeetCode%20923%20-%203Sum%20With%20Multiplicity.md) *(Medium)* — Converging pointers + combinatorics for duplicate counts.
  - [LeetCode 1679 - Max Number of K-Sum Pairs](./LeetCode%201679%20-%20Max%20Number%20of%20K-Sum%20Pairs.md) *(Medium)* — Sort + inward pointers (or hash map complement).

### Pattern 2: In-Place Read/Write & Multi-Way Partitioning
- **Core Idea:** `fast` scans every element while `slow` marks the boundary of the processed result. For 3-way partitioning (Dutch National Flag), maintain `low`, `mid`, and `high` boundaries.
- **Trigger Signals:** *"Compress string in-place"*, *"sort 0s, 1s, 2s in one pass"*, *"remove duplicates / K-diff pairs"*.
- **Problems:**
  - [LeetCode 75 - Sort Colors](./LeetCode%2075%20-%20Sort%20Colors.md) *(Medium)* — Dutch National Flag 3-way partition (`low, mid, high`).
  - [LeetCode 443 - String Compression](./LeetCode%20443%20-%20String%20Compression.md) *(Medium)* — Fast read pointer groups runs; slow write pointer overwrites in-place.
  - [LeetCode 532 - K-diff Pairs in an Array](./LeetCode%20532%20-%20K-diff%20Pairs%20in%20an%20Array.md) *(Medium)* — Same-direction `l, r` with duplicate skipping (`nums[r] - nums[l] == k`).

### Pattern 3: Reverse Merge & Prefix-Suffix Boundary Matching
- **Core Idea:** When merging into an array with trailing buffer space, fill **from the back** to avoid overwriting unread elements. Or keep a sorted prefix `0..l` and sorted suffix `r..n-1` and advance `l` / `r` to find the shortest middle removal.
- **Trigger Signals:** *"Merge sorted arrays in-place"*, *"shortest subarray to remove/sort"*, *"find K closest elements"*.
- **Problems:**
  - [LeetCode 88 - Merge Sorted Array](./LeetCode%2088%20-%20Merge%20Sorted%20Array.md) *(Easy)* — Three pointers filling from index `m + n - 1` backward.
  - [LeetCode 581 - Shortest Unsorted Continuous Subarray](./LeetCode%20581%20-%20Shortest%20Unsorted%20Continuous%20Subarray.md) *(Medium)* — Left/right monotonic extremes sweep in $O(N)$ time, $O(1)$ space.
  - [LeetCode 1574 - Shortest Subarray to be Removed to Make Array Sorted](./LeetCode%201574%20-%20Shortest%20Subarray%20to%20be%20Removed%20to%20Make%20Array%20Sorted.md) *(Medium)* — Non-decreasing prefix + suffix two-pointer merge.
  - [LeetCode 658 - Find K Closest Elements](./LeetCode%20658%20-%20Find%20K%20Closest%20Elements.md) *(Medium)* — Shrink `[l, r]` window down to size $K$ (or binary search left bound).

### Pattern 4: Fast & Slow Pointers (Floyd's Cycle Detection)
- **Core Idea:** Advance `slow` by 1 step and `fast` by 2 steps. If a directed functional graph has a cycle, `fast` must lap `slow`.
- **Trigger Signals:** *"Circular array loop"*, *"cycle detection in $O(1)$ space"*.
- **Problems:**
  - [LeetCode 457 - Circular Array Loop](./LeetCode%20457%20-%20Circular%20Array%20Loop.md) *(Medium)* — Fast/slow cycle detection with same-sign & length-$>1$ checks.

### Pattern 5: Greedy / Windowed Two-Pointer Hybrids
- **Core Idea:** Pair two pointers with greedy boundaries (last-occurrence sweep for partition labels, nearest heater pointer, or merging two max-subsequence arrays).
- **Problems:**
  - [LeetCode 475 - Heaters](./LeetCode%20475%20-%20Heaters.md) *(Medium)* — Sort houses & heaters, advance heater pointer greedily to nearest heater.
  - [LeetCode 567 - Permutation in String](./LeetCode%20567%20-%20Permutation%20in%20String.md) *(Medium)* — Fixed-size two-pointer window with 26-char frequency match.
  - [LeetCode 763 - Partition Labels](./LeetCode%20763%20-%20Partition%20Labels.md) *(Medium)* — Expand `end = max(end, last[c])` until `i == end`.
  - [LeetCode 321 - Create Maximum Number](./LeetCode%20321%20-%20Create%20Maximum%20Number.md) *(Hard)* — Monotonic stack extraction + greedy two-pointer lexicographical merge.

---

## 4. Cross-Chapter Bridges & Tradeoffs
- **Two Pointers vs. Sliding Window:** Two Pointers often works on **sorted** arrays (converging from ends) or **in-place** rewrites; [03. Sliding Window](../03.%20Sliding%20Window/pattern.md) maintains a contiguous `[l..r]` range invariant on **unsorted** sequences.
- **Two Pointers vs. Binary Search:** Problems like LC 658 and LC 475 can be solved with either $O(N)$ two-pointer sweeps (after sorting) or $O(\log N)$ [06. Binary Search](../06.%20Binary%20Search/pattern.md).
