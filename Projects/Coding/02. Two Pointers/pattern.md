# Chapter 02: Two Pointers — Pattern Guide

> **Navigation:** [← Arrays & Hashing](../01.%20Arrays%20%26%20Hashing/pattern.md) | [Coding Home](../README.md) | [Masterclass Index](../Coding%20-%20LeetCode%20Masterclass%20Index.md) | [Next: Sliding Window →](../03.%20Sliding%20Window/pattern.md)

---

## 1. Core Intuition & Complexity Cheat Sheet

Two Pointers eliminates nested $O(N^2)$ loops by maintaining **two indices that move monotonically** through a sequence—either converging from both ends, chasing each other in the same direction (read/write or fast/slow), or merging two sorted arrays from the back. Because each pointer moves at most $N$ steps, total work drops to $O(N)$ with $O(1)$ extra space.

**Reach for Two Pointers when you see:**
- A **sorted** array (or one you are allowed to sort) asking for pairs, triplets, or closest elements.
- **In-place** array/string modification (partitioning, deduplication, compression, merging).
- **Palindrome** verification or **cycle detection** in a functional array graph.

| Variety | Pointer Motion | Time | Space |
| :--- | :--- | :--- | :--- |
| Converging (`l = 0, r = n - 1`) | Opposite ends inward | $O(N)$ (or $O(N \log N)$ if sorting needed) | $O(1)$ |
| Read/Write or 3-Way Partition | Same direction / 3 boundaries | $O(N)$ | $O(1)$ |
| Reverse Merge (`m+n-1` backward) | Right-to-left | $O(M + N)$ | $O(1)$ |
| Floyd's Cycle Detection | `slow +1`, `fast +2` | $O(N)$ | $O(1)$ |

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

## 3. Sub-Patterns, Short Notes, Techniques & Chapter Problems

### Pattern 1: Inward-Converging Pointers (`left < right`)
- **Core Idea:** On a sorted array (or symmetric string), place `l = 0, r = n - 1`. If `curr < target`, advancing `l` strictly increases `curr`; if `curr > target`, decrementing `r` strictly decreases `curr`.
- **Short Notes & Techniques by Variety:**
  - **Sorted 2-Sum / Sum of Squares:** Search space $[0, \lfloor \sqrt{c} \rfloor]$ for `a^2 + b^2 = c` uses `l <= r` (since `a == b` is allowed!).
  - **Triangle Count (`a + b > c`):** Sort ascending, fix the **largest** side `nums[k]` from `n - 1` down to `2`, and run `l = 0, r = k - 1`. Whenever `nums[l] + nums[r] > nums[k]`, **all** elements `l, l+1, ..., r-1` form valid pairs with `r`, so add `r - l` in $O(1)$ and do `r -= 1`!
  - **Multiplicity Counting (LC 923):** When `nums[l] + nums[r] == target`: if `nums[l] != nums[r]`, count `cnt_l * cnt_r`; if `nums[l] == nums[r]`, add `m * (m - 1) // 2` where `m = r - l + 1`, then break.
  - **Palindrome Skipping:** Advance `l` while `not s[l].isalnum()` (guarding `l < r`), same for `r`, then compare `.lower()`.
- **Common Pitfalls:** Using `l < r` when `l == r` is valid (e.g., `c = 2 = 1^2 + 1^2` in LC 633); fixing the *smallest* side instead of the *largest* side in *Valid Triangle Number* (breaks monotonicity).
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

---

### Pattern 2: In-Place Read/Write & Multi-Way Partitioning
- **Core Idea:** `fast` scans every element while `slow` marks the boundary of the processed result. For 3-way partitioning (Dutch National Flag), maintain `low`, `mid`, and `high` boundaries.
- **Short Notes & Techniques by Variety:**
  - **Dutch National Flag (0s, 1s, 2s):** Invariant: `[0..low-1]` are `0`, `[low..mid-1]` are `1`, `[mid..high]` are unknown, `[high+1..n-1]` are `2`.
    - `nums[mid] == 0`: swap `low, mid`, advance **both** `low += 1, mid += 1`.
    - `nums[mid] == 1`: `mid += 1`.
    - `nums[mid] == 2`: swap `mid, high`, decrement `high -= 1` (**do NOT advance `mid`** because the swapped-in element from `high` is uninspected!).
  - **Run-Length String Compression:** Use `read` to scan a contiguous group (`group_len`), write `chars[write] = ch`, and if `group_len > 1`, write each digit of `str(group_len)`.
  - **Same-Direction K-Diff Pairs:** Sort `nums`, keep `l = 0, r = 1`. Ensure `l < r` (`if l == r: r += 1`), and skip duplicates of `nums[l]` after finding a match.
- **Common Pitfalls:** Advancing `mid` after swapping with `high` in Dutch National Flag; forgetting `l == r` guard in *K-diff Pairs* when `k == 0`.
- **Template (Dutch National Flag):**
  ```python
  low, mid, high = 0, 0, len(nums) - 1
  while mid <= high:
      if nums[mid] == 0:
          nums[low], nums[mid] = nums[mid], nums[low]
          low += 1; mid += 1
      elif nums[mid] == 1:
          mid += 1
      else:
          nums[mid], nums[high] = nums[high], nums[mid]
          high -= 1
  ```
- **Problems:**
  - [LeetCode 75 - Sort Colors](./LeetCode%2075%20-%20Sort%20Colors.md) *(Medium)* — Dutch National Flag 3-way partition (`low, mid, high`).
  - [LeetCode 443 - String Compression](./LeetCode%20443%20-%20String%20Compression.md) *(Medium)* — Fast read pointer groups runs; slow write pointer overwrites in-place.
  - [LeetCode 532 - K-diff Pairs in an Array](./LeetCode%20532%20-%20K-diff%20Pairs%20in%20an%20Array.md) *(Medium)* — Same-direction `l, r` with duplicate skipping (`nums[r] - nums[l] == k`).

---

### Pattern 3: Reverse Merge & Prefix-Suffix Boundary Matching
- **Core Idea:** When merging into an array with trailing buffer space, fill **from the back** to avoid overwriting unread elements. Or keep a sorted prefix `0..l` and sorted suffix `r..n-1` and bridge them.
- **Short Notes & Techniques by Variety:**
  - **Reverse Merge (`nums1` has size `m + n`):** Compare `nums1[p1]` and `nums2[p2]` from the end (`p1 = m - 1, p2 = n - 1, write = m + n - 1`). After the loop, only copy remaining `nums2[:p2+1]` (if `p1` remains, it's already in place!).
  - **Shortest Unsorted Subarray (2-Pass Extremes):** Scan left-to-right tracking `max_so_far`; the *last* index where `nums[i] < max_so_far` is `right`. Scan right-to-left tracking `min_so_far`; the *last* index where `nums[i] > min_so_far` is `left`. Answer is `right - left + 1` (or `0` if sorted).
  - **Prefix + Suffix Bridge (LC 1574):** Find longest non-decreasing prefix `[0..left]` and suffix `[right..n-1]`. Baseline answer is `min(n - left - 1, right)`. Then run `i = 0..left, j = right..n-1`: if `arr[i] <= arr[j]`, update `ans = min(ans, j - i - 1)` and `i += 1`; else `j += 1`.
- **Common Pitfalls:** In LC 1574, forgetting the case where the entire array is already sorted (`left == n - 1 -> return 0`), or missing pure-prefix / pure-suffix removals.
- **Problems:**
  - [LeetCode 88 - Merge Sorted Array](./LeetCode%2088%20-%20Merge%20Sorted%20Array.md) *(Easy)* — Three pointers filling from index `m + n - 1` backward.
  - [LeetCode 581 - Shortest Unsorted Continuous Subarray](./LeetCode%20581%20-%20Shortest%20Unsorted%20Continuous%20Subarray.md) *(Medium)* — Left/right monotonic extremes sweep in $O(N)$ time, $O(1)$ space.
  - [LeetCode 1574 - Shortest Subarray to be Removed to Make Array Sorted](./LeetCode%201574%20-%20Shortest%20Subarray%20to%20be%20Removed%20to%20Make%20Array%20Sorted.md) *(Medium)* — Non-decreasing prefix + suffix two-pointer merge.
  - [LeetCode 658 - Find K Closest Elements](./LeetCode%20658%20-%20Find%20K%20Closest%20Elements.md) *(Medium)* — Shrink `[l, r]` window down to size $K$ (or binary search left bound).

---

### Pattern 4: Fast & Slow Pointers (Floyd's Cycle Detection)
- **Core Idea:** Advance `slow` by 1 step and `fast` by 2 steps. If a directed functional graph has a cycle, `fast` must lap `slow`.
- **Short Notes & Techniques by Variety:**
  - **Circular Array Loop Rules:** (1) All steps in a cycle must have the **same sign** (`(nums[i] > 0) == is_forward`), and (2) cycle length must be **$> 1$** (`nxt(i) != i`).
  - **Amortized $O(N)$ Pruning:** Once a starting node fails (direction flips or self-loop), mark all nodes visited along that path as `0` so they are never re-traversed!
- **Common Pitfalls:** Negative modulo in C++/Java (`((i + nums[i]) % n + n) % n`); forgetting to check `nxt(slow) != slow` for 1-element self-loops.
- **Problems:**
  - [LeetCode 457 - Circular Array Loop](./LeetCode%20457%20-%20Circular%20Array%20Loop.md) *(Medium)* — Fast/slow cycle detection with same-sign & length-$>1$ checks.

---

### Pattern 5: Greedy / Windowed Two-Pointer Hybrids
- **Core Idea:** Pair two pointers with greedy boundaries (last-occurrence sweep, nearest-resource pointer, or lexicographical merge).
- **Short Notes & Techniques by Variety:**
  - **Last-Occurrence Partitioning (LC 763):** Precompute `last[ch]`. Scan `i`, expand `end = max(end, last[s[i]])`. When `i == end`, all characters inside `[start..end]` never appear later — cut and set `start = i + 1`.
  - **Nearest Heater Sweep (LC 475):** Sort both `houses` and `heaters`. For each `house`, advance heater index `j` while `abs(heaters[j + 1] - house) <= abs(heaters[j] - house)` (`<=` handles duplicate heater positions!).
  - **Lexicographical Merge (LC 321):** When comparing two suffix slices `a[i:]` vs `b[j:]` to pick the larger digit, compare **the entire remaining slices** (not just `a[i]` vs `b[j]`) to break ties properly!
- **Common Pitfalls:** Using `<` instead of `<=` in *Heaters* when consecutive heaters share the same coordinate; breaking ties in *Create Maximum Number* by single element instead of suffix comparison.
- **Problems:**
  - [LeetCode 475 - Heaters](./LeetCode%20475%20-%20Heaters.md) *(Medium)* — Sort houses & heaters, advance heater pointer greedily to nearest heater.
  - [LeetCode 567 - Permutation in String](./LeetCode%20567%20-%20Permutation%20in%20String.md) *(Medium)* — Fixed-size two-pointer window with 26-char frequency match.
  - [LeetCode 763 - Partition Labels](./LeetCode%20763%20-%20Partition%20Labels.md) *(Medium)* — Expand `end = max(end, last[c])` until `i == end`.
  - [LeetCode 321 - Create Maximum Number](./LeetCode%20321%20-%20Create%20Maximum%20Number.md) *(Hard)* — Monotonic stack extraction + greedy two-pointer lexicographical merge.

---

## 4. Quick-Reference Variety Matrix

| If You See... | Use This Technique | Key Invariant |
| :--- | :--- | :--- |
| Sorted pair / triplet / triangle | Inward converging `l, r` | Move `l` up if too small, `r` down if too big |
| Sort 3 distinct values in $O(1)$ space | Dutch National Flag (`low, mid, high`) | Only advance `mid` on `0` or `1`, never on `2` |
| Merge sorted arrays with trailing zeros | 3 pointers from back (`m + n - 1`) | Only copy leftover `nums2` at end |
| Cycle in array jumps | Floyd's `slow, fast` + `0` pruning | Same sign & `nxt(i) != i` |
| Partition string so chars stay together | `end = max(end, last[c])` | Cut whenever `i == end` |

---

## 5. Cross-Chapter Bridges & Tradeoffs
- **Two Pointers vs. Sliding Window:** Two Pointers often works on **sorted** arrays (converging from ends) or **in-place** rewrites; [03. Sliding Window](../03.%20Sliding%20Window/pattern.md) maintains a contiguous `[l..r]` range invariant on **unsorted** sequences.
- **Two Pointers vs. Binary Search:** Problems like LC 658 and LC 475 can be solved with either $O(N)$ two-pointer sweeps (after sorting) or $O(\log N)$ [06. Binary Search](../06.%20Binary%20Search/pattern.md).