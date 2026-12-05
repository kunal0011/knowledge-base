# Chapter 01: Arrays & Hashing — Pattern Guide

> **Navigation:** [Coding Home](../README.md) | [Masterclass Index](../Coding%20-%20LeetCode%20Masterclass%20Index.md) | [Next: Two Pointers →](../02.%20Two%20Pointers/pattern.md)

---

## 1. Core Intuition & Complexity Cheat Sheet

Arrays & Hashing is the **foundation of $O(N)$ interview problem solving**. Whenever a brute-force solution inspects all pairs $(i, j)$ in $O(N^2)$ or repeatedly scans an array for membership/counts, hashing trades $O(N)$ space for $O(1)$ average lookup, while structural array tricks (prefix/suffix products, cyclic sort, in-place matrix transforms) eliminate extra passes or space altogether.

**Reach for Arrays & Hashing when you see:**
- *"Find a pair / subarray / duplicate / missing value"* in an **unsorted** array.
- *"Group or compare items by frequency / anagram / canonical key"*.
- *"Compute something for every index excluding itself"* or *"subarray sum equals $K$ (with negatives)"*.
- *"In-place $O(1)$ space on an array of values in $[1, N]$ or an $N \times N$ matrix"*.

| Input Constraint | Target Complexity | Likely Technique |
| :--- | :--- | :--- |
| $N \le 10^5$ (unsorted, exact match/count) | $O(N)$ time, $O(N)$ space | Hash Map / Hash Set / Prefix Sum + Map |
| $N \le 10^5$, values in $[1, N]$, $O(1)$ extra space | $O(N)$ time, $O(1)$ space | Cyclic Sort (Index-as-Hash) |
| $N \le 10^5$, intervals / triplets | $O(N \log N)$ time | Sort + Merge / Two-Pointer Sweep / Min-Heap |
| $N \times N$ matrix ($N \le 1000$) | $O(N^2)$ time, $O(1)$ space | Transpose + Reverse / 4-Wall Simulation |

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
    A --> D{"Ordering or<br/>Data Structure?"}
    D -- "Top-K by frequency" --> P2
    D -- "Overlapping intervals" --> P6["Pattern 6: Sorting & Interval Sweep"]
    D -- "O(1) insert/delete or Serialization" --> P7["Pattern 7: Bucket Sort & Structure Design"]
```

---

## 3. Sub-Patterns, Short Notes, Techniques & Chapter Problems

### Pattern 1: Hash Map Complement & Set Membership
- **Core Idea:** Store visited elements (`seen`) as you scan left-to-right. Query `target - x` or membership in $O(1)$ instead of scanning forward in $O(N)$.
- **Short Notes & Techniques by Variety:**
  - **One-Pass Complement (`a + b = target`):** Check `target - x in seen` *before* inserting `seen[x] = i` so an element is never paired with itself.
  - **Sequence-Start Detection (`O(N)` Consecutive Run):** Put all numbers in a `set`. Only start counting upward (`while curr + 1 in s`) when `x - 1 not in s`. Each number is visited at most twice $\implies O(N)$ total!
  - **Early-Exit Membership:** For duplicate detection, `len(set(nums)) < len(nums)` or incremental `if x in seen: return True` avoids sorting ($O(N \log N)$).
- **Common Pitfalls:** Inserting into `seen` before checking `target - x` can pair an element with itself (for example, `[3], target=6` should not return `[0, 0]`); each value only needs to seed a sequence once in *Longest Consecutive Sequence*, which is naturally handled by using a set.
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

---

### Pattern 2: Canonical Key & Frequency Counting
- **Core Idea:** Map equivalent objects (like anagrams) to an invariant **canonical key** so they collide in the same hash bucket.
- **Short Notes & Techniques by Variety:**
  - **Fixed-Alphabet Count Tuple vs. Sorted String:** For lowercase English letters, a 26-int tuple `tuple(count)` takes $O(L)$ time to build vs. $O(L \log L)$ for `"".join(sorted(s))`. In Python, `list` is unhashable — always convert to `tuple`.
  - **Frequency Bucket Sort (Top-K in $O(N)$):** Since frequency $f \in [1, N]$, create `buckets = [[] for _ in range(len(nums) + 1)]`, append each `num` into `buckets[freq]`, and scan `buckets` from `N` down to `1` until $K$ elements are collected.
  - **Single-Array Balance Check:** For two strings of equal length, increment `cnt[c1]` and decrement `cnt[c2]` in one 26-slot array; valid iff all slots are `0`.
- **Common Pitfalls:** Using `str` concatenation without delimiters for count keys (e.g., `"110"` vs `"1" + "10"` — use `tuple` or `"#"` delimiter); forgetting length equality check first in *Valid Anagram*.
- **Template (Top-K Bucket Sort):**
  ```python
  counts = Counter(nums)
  buckets = [[] for _ in range(len(nums) + 1)]
  for num, freq in counts.items():
      buckets[freq].append(num)
  res = []
  for f in range(len(buckets) - 1, 0, -1):
      for num in buckets[f]:
          res.append(num)
          if len(res) == k:
              return res
  ```
- **Problems:**
  - [LeetCode 242 - Valid Anagram](./LeetCode%20242%20-%20Valid%20Anagram.md) *(Easy)* — Fixed 26-char frequency array.
  - [LeetCode 49 - Group Anagrams](./LeetCode%2049%20-%20Group%20Anagrams.md) *(Medium)* — Canonical tuple/sorted key grouping.
  - [LeetCode 347 - Top K Frequent Elements](./LeetCode%20347%20-%20Top%20K%20Frequent%20Elements.md) *(Medium)* — Frequency map + $O(N)$ bucket sort by frequency.

---

### Pattern 3: Prefix / Suffix Accumulation (+ Hash Map)
- **Core Idea:** Precompute cumulative sums or products. Because $\text{sum}(i..j) = P[j] - P[i-1]$, finding a subarray with sum $K$ reduces to counting how many times $P[j] - K$ appeared earlier.
- **Short Notes & Techniques by Variety:**
  - **Prefix Sum + Frequency Map (Handles Negatives!):** Initialize `prefix_counts = {0: 1}` to count subarrays starting at index `0`. At each element, query `curr - k` *before* updating `prefix_counts[curr] += 1`.
  - **2-Pass Prefix/Suffix Product (No Division):** In pass 1 (left-to-right), write `res[i] = prefix_prod` then multiply `prefix_prod *= nums[i]`. In pass 2 (right-to-left), multiply `res[i] *= suffix_prod` then `suffix_prod *= nums[i]`. Achieves $O(1)$ extra space!
  - **Divisibility / Parity Variants:** Store `curr % k` (or parity bitmask) in the map when looking for multiples of $K$ or equal counts of two symbols (map `A -> +1, B -> -1`, look for same prefix sum).
- **Dry Run (`nums = [1, 1, 1], k = 2`):** `prefix_counts = {0: 1}`.
  - `x=1`: `curr=1`, `1-2=-1` (0), `map={0:1, 1:1}`
  - `x=1`: `curr=2`, `2-2=0` (`+1 -> ans=1`), `map={0:1, 1:1, 2:1}`
  - `x=1`: `curr=3`, `3-2=1` (`+1 -> ans=2`), `map={..., 3:1}` $\implies$ `ans = 2`.
- **Common Pitfalls:** Forgetting `{0: 1}` seed; updating `prefix_counts[curr]` *before* checking `curr - k` (breaks when `k == 0`).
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

---

### Pattern 4: In-Place Index-as-Hash (Cyclic Sort)
- **Core Idea:** When values lie in $[1, N]$ (or $[0, N-1]$), the array's own indices act as the hash table. Place each valid value $v$ at index $v - 1$ via swaps.
- **Short Notes & Techniques by Variety:**
  - **Cyclic Placement (`while` not `if`):** Keep swapping `nums[i]` with `nums[nums[i] - 1]` *while* `1 <= nums[i] <= n` and `nums[nums[i] - 1] != nums[i]`. Use `while` because the newly arrived element at `i` might also belong elsewhere!
  - **Sign-Flipping Alternative (Read-Only Values):** If values are all in $[1, N]$ and you just need duplicates/missing, negate `nums[abs(x) - 1]` to mark presence. Cyclic sort is more general because it ignores $\le 0$ and $> N$.
- **Common Pitfalls:** Avoid `nums[i], nums[nums[i] - 1] = ...` in Python because the assignment targets are evaluated after the RHS, and `nums[i]` can change before `nums[nums[i] - 1]` is resolved. Always assign `j = nums[i] - 1` first; the swap also needs `nums[j] != nums[i]` to prevent an infinite loop.
- **Template:**
  ```python
  n = len(nums)
  for i in range(n):
      while 1 <= nums[i] <= n and nums[nums[i] - 1] != nums[i]:
          j = nums[i] - 1
          nums[i], nums[j] = nums[j], nums[i]
  for i in range(n):
      if nums[i] != i + 1:
          return i + 1
  return n + 1
  ```
- **Problems:**
  - [LeetCode 41 - First Missing Positive](./LeetCode%2041%20-%20First%20Missing%20Positive.md) *(Hard)* — Cyclic placement of values $1 \le v \le N$.

---

### Pattern 5: Matrix Coordinate & Boundary Simulation
- **Core Idea:** Decompose 2D transformations into simple 1D/algebraic primitives or shrink 4 boundary pointers.
- **Short Notes & Techniques by Variety:**
  - **90° Clockwise Rotation:** `Transpose` (`matrix[i][j] <-> matrix[j][i]` for `j > i`) followed by `Reverse each row`. (For 90° counter-clockwise: Transpose + Reverse each column, or Reverse rows + Transpose.)
  - **Spiral Traversal (4-Wall Shrink):** Maintain `top, bottom, left, right`. After traversing top row (`top += 1`) and right col (`right -= 1`), **re-check** `if top <= bottom:` before bottom row and `if left <= right:` before left col to avoid double-visiting a single-row/single-col remainder!
  - **Sub-box Hashing:** In a $9 \times 9$ grid, box index is `(r // 3, c // 3)` or `3 * (r // 3) + (c // 3)`. Bitmasks (`int` of 9 bits per row/col/box) reduce space to 27 integers.
- **Common Pitfalls:** Double-swapping during transpose (`for j in range(n)` undoes the swap — must use `range(i + 1, n)`); missing the `top <= bottom` / `left <= right` guard in non-square spiral matrices.
- **Problems:**
  - [LeetCode 36 - Valid Sudoku](./LeetCode%2036%20-%20Valid%20Sudoku.md) *(Medium)* — Row/Col/Box `(r // 3, c // 3)` set or bitmask hashing.
  - [LeetCode 48 - Rotate Image](./LeetCode%2048%20-%20Rotate%20Image.md) *(Medium)* — Transpose + row reversal.
  - [LeetCode 54 - Spiral Matrix](./LeetCode%2054%20-%20Spiral%20Matrix.md) *(Medium)* — Shrinking 4-wall boundary simulation.

---

### Pattern 6: Sorting, Two-Pointer Reduction & Interval Sweep
- **Core Idea:** Sorting turns chaotic comparisons into monotonic scans.
- **Short Notes & Techniques by Variety:**
  - **Merge Overlapping Intervals:** Sort by `start`. If `curr.start <= merged[-1].end`, extend `merged[-1].end = max(merged[-1].end, curr.end)`; else append `curr`.
  - **Peak Concurrency (Meeting Rooms II):** Either (a) sort by `start`, keep a min-heap of active `end` times (`if heap[0] <= start: heappop`), or (b) split into `(start, +1)` and `(end, -1)` events (sort ties with `-1` before `+1` so back-to-back meetings don't overlap) and track max running sum.
  - **k-Sum via Sort + Converging Pointers:** Fix outer elements, run `l, r` inward, and **skip duplicates** at all applicable loop levels: the outer index (`if i > 0 and nums[i] == nums[i-1]: continue`) and both converging pointers (`while l < r and nums[l] == nums[l-1]: l += 1`; `while l < r and nums[r] == nums[r+1]: r -= 1` after moving either pointer).
  - **Custom Tuple Sort Keys:** Return a tuple `(priority_tier, secondary_key, tiebreaker)` from `key=lambda x: ...` instead of writing fragile `cmp_to_key` comparators.
- **Common Pitfalls:** In *Meeting Rooms II*, processing `(t, +1)` before `(t, -1)` at the same timestamp `t` overcounts by 1; in *3Sum*, forgetting to skip duplicate `nums[i]`, `nums[l]`, or `nums[r]` can return repeated triples.
- **Problems:**
  - [LeetCode 15 - 3Sum](./LeetCode%2015%20-%203Sum.md) *(Medium)* — Sort + fix one element + two-pointer sweep with duplicate skipping.
  - [LeetCode 56 - Merge Intervals](./LeetCode%2056%20-%20Merge%20Intervals.md) *(Medium)* — Sort by start time + greedy overlap merge.
  - [LeetCode 253 - Meeting Rooms II](./LeetCode%20253%20-%20Meeting%20Rooms%20II.md) *(Medium)* — Chronological event sweep / min-heap of end times.
  - [LeetCode 937 - Reorder Data in Log Files](./LeetCode%20937%20-%20Reorder%20Data%20in%20Log%20Files.md) *(Medium)* — Stable custom tuple sort key.

---

### Pattern 7: Serialization, Simulation & $O(1)$ Data Structure Design
- **Core Idea:** Combine complementary structures so each supports the operation the other cannot, or design unambiguous framing protocols.
- **Short Notes & Techniques by Variety:**
  - **$O(1)$ RandomizedSet (Array + HashMap):** Arrays give $O(1)$ random access (`random.choice`), HashMaps give $O(1)$ lookup. To delete in $O(1)$ from the array, **swap the target element with the last element**, update the swapped element's index in the map, and `pop()` the tail!
  - **Delimiter-Free Serialization:** Never join with a raw character like `","` (which can appear in data). Use **length-prefixed framing** `f"{len(s)}#{s}"` — the decoder reads digits until `#`, then slices exactly `length` characters.
  - **Greedy Line Packing:** Accumulate words while `line_len + spaces + len(word) <= maxWidth`. Distribute `extra_spaces // gaps` evenly and give `+1` extra space to the leftmost `extra_spaces % gaps` gaps; left-justify the last line or single-word lines.
- **Common Pitfalls:** In *RandomizedSet*, deleting the last element requires no swap: update the map for a moved last element, then `del pos[val]` and `pop()` the tail; the swap branch is only needed when `idx != last_idx`. In *Text Justification*, a single-word or final line has `gaps == 0`, so handle it separately instead of dividing by zero.
- **Problems:**
  - [LeetCode 380 - Insert Delete GetRandom O(1)](./LeetCode%20380%20-%20Insert%20Delete%20GetRandom%20O%281%29.md) *(Medium)* — Array + `val -> index` map with swap-with-tail removal.
  - [LeetCode 271 - Encode and Decode Strings](./LeetCode%20271%20-%20Encode%20and%20Decode%20Strings.md) *(Medium)* — Length-prefixed framing (`len#payload`).
  - [LeetCode 68 - Text Justification](./LeetCode%2068%20-%20Text%20Justification.md) *(Hard)* — Greedy line packing & remainder space distribution.

---

## 4. Quick-Reference Variety Matrix

| If You See... | Use This Technique | Complexity |
| :--- | :--- | :--- |
| Unsorted pair sum / membership | Hash Map (`target - x`) / Hash Set | $O(N)$ / $O(N)$ |
| Longest consecutive run in unsorted array | Set + start only when `x - 1 not in s` | $O(N)$ / $O(N)$ |
| Group anagrams / Top-K frequent | 26-count tuple key / Frequency Bucket Sort | $O(N)$ / $O(N)$ |
| Subarray sum = $K$ (with negatives) | Prefix Sum + `{0: 1}` HashMap | $O(N)$ / $O(N)$ |
| Missing/duplicate in $[1, N]$, $O(1)$ space | Cyclic Sort (`nums[i]` to `nums[i]-1`) | $O(N)$ / $O(1)$ |
| Overlapping intervals / peak rooms | Sort by `start` / Min-heap of `end`s | $O(N \log N)$ |
| $O(1)$ insert, delete, getRandom | `list` + `dict` with swap-with-last removal | $O(1)$ / $O(N)$ |

---

## 5. Cross-Chapter Bridges & Tradeoffs
- **Prefix Sum + HashMap vs. Sliding Window:** Use Sliding Window when all numbers are **non-negative** (monotonicity holds); switch to **Prefix Sum + HashMap** (LC 560) when **negative numbers** exist.
- **Bucket Sort vs. Heap:** For *Top K Frequent* (LC 347), Bucket Sort gives $O(N)$ worst-case time, whereas a Min-Heap in [09. Heap & Priority Queue](../09.%20Heap%20%26%20Priority%20Queue/pattern.md) uses $O(N \log K)$ and handles streaming data better.