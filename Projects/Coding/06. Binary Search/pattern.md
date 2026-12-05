# Chapter 06: Binary Search — Pattern Guide

> **Navigation:** [← Queue](../05.%20Queue/pattern.md) | [Coding Home](../README.md) | [Masterclass Index](../Coding%20-%20LeetCode%20Masterclass%20Index.md) | [Next: Linked List →](../07.%20Linked%20List/pattern.md)

---

## 1. Core Intuition & Complexity Cheat Sheet

Binary Search is not just for finding a number in a sorted array—it works on **any monotonic predicate `P(x)`** that transitions from `False` to `True` (or `True` to `False`) once. Each midpoint comparison eliminates half of the remaining search space, giving $O(\log N)$ or $O(N \log(\text{Range}))$ solutions.

**Reach for Binary Search when you see:**
- **Sorted** or **rotated-sorted** arrays, or **2D sorted matrices**.
- **"Find the minimum/maximum feasible X"** (*Koko Eating Bananas*, *Capacity to Ship*, *Split Array Largest Sum*).
- **First / Last occurrence**, **peak element**, or **$O(N \log N)$ LIS**.

| Variety | Search Domain | Time |
| :--- | :--- | :--- |
| Standard / Boundary (`lower_bound`) | Array indices `[0, N-1]` | $O(\log N)$ |
| Rotated / Peak / Parity | Array indices `[0, N-1]` | $O(\log N)$ (or $O(N)$ worst-case w/ duplicates) |
| 2D Matrix (row-sorted vs. row+col) | Virtual 1D vs. Top-Right Staircase | $O(\log(MN))$ vs. $O(M + N)$ |
| Answer Space (`feasible(mid)`) | Value range `[lo, hi]` | $O(N \log(\text{hi} - \text{lo}))$ |
| Partition Cut (`Median of 2 Sorted`) | Cut index in smaller array | $O(\log(\min(M, N)))$ |

---

## 2. Pattern Ideation & Decision Flowchart

```mermaid
flowchart TD
    A["Binary Search Problem"] --> B{"Searching an explicit<br/>sorted array?"}
    B -- "Standard / Lower & Upper Bound" --> P1["Pattern 1: Standard & Boundary Search"]
    B -- "Rotated sorted or inflection point" --> P2["Pattern 2: Rotated / Inflection / Peak Search"]
    B -- "2D sorted matrix" --> P3["Pattern 3: 2D Matrix Coordinate / Staircase Search"]
    B -- "Minimize max or maximize min feasible X" --> P4["Pattern 4: Binary Search on Answer Space"]
    B -- "Partition / LIS / Weighted CDF" --> P5["Pattern 5: Partition, Patience Sorting & CDF"]
```

---

## 3. Sub-Patterns, Short Notes, Techniques & Chapter Problems

### Pattern 1: Standard, Lower/Upper Bound & Timestamp Search
- **Core Idea:** Use closed `[l, r]` or half-open `[l, r)` invariants consistently.
- **Short Notes & Techniques by Variety:**
  - **Exact Match (`while l <= r`):** `mid = l + (r - l) // 2` (prevents overflow in C++/Java). Return `mid` on hit, else `l = mid + 1` or `r = mid - 1`.
  - **Leftmost / Lower Bound (`first >= target`):** Use `while l < r:`: if `nums[mid] >= target: r = mid` else `l = mid + 1`. Returns `l` (initialize `r = len(nums)` if target can be larger than all elements!).
  - **Rightmost / Upper Bound (`last <= target`):** Either compute `lower_bound(target + 1) - 1`, or bias `mid = (l + r + 1) // 2` so `l = mid` doesn't infinite-loop when `r == l + 1`!
  - **Time-Map (LC 981):** Because timestamps are strictly increasing per key, append `(ts, val)` to a list and run `bisect_right` (upper bound on `ts`).
- **Common Pitfalls:** Infinite loop with `l = mid` when `mid = (l + r) // 2` (when `r = l + 1`, `mid == l` forever!); returning `-1` when `l == len(nums)` without bounds check.
- **Template (Lower Bound — First Index Where `cond(mid)` is True):**
  ```python
  l, r = 0, len(nums)  # half-open [l, r)
  while l < r:
      mid = (l + r) // 2
      if nums[mid] >= target:
          r = mid
      else:
          l = mid + 1
  return l
  ```
- **Problems:**
  - [LeetCode 704 - Binary Search](./LeetCode%20704%20-%20Binary%20Search.md) *(Easy)* — Foundational closed-interval search.
  - [LeetCode 35 - Search Insert Position](./LeetCode%2035%20-%20Search%20Insert%20Position.md) *(Easy)* — Lower bound invariant (`first >= target`).
  - [LeetCode 34 - Find First and Last Position of Element in Sorted Array](./LeetCode%2034%20-%20Find%20First%20and%20Last%20Position%20of%20Element%20in%20Sorted%20Array.md) *(Medium)* — Dual boundary-biased binary search.
  - [LeetCode 981 - Time Based Key-Value Store](./LeetCode%20981%20-%20Time%20Based%20Key-Value%20Store.md) *(Medium)* — Hash map + floor binary search on timestamps.

---

### Pattern 2: Rotated Sorted, Inflection & Peak / Parity Search
- **Core Idea:** Even when rotated or unsorted with a local property, **one half is always sorted** (or has a guaranteed upward slope).
- **Short Notes & Techniques by Variety:**
  - **Rotated Search (LC 33):** Check `if nums[l] <= nums[mid]:` (left half sorted). If `nums[l] <= target < nums[mid]`, search left (`r = mid - 1`), else search right (`l = mid + 1`). Otherwise right half is sorted (`nums[mid] < target <= nums[r]`).
  - **Rotated Search w/ Duplicates (LC 81):** When `nums[l] == nums[mid] == nums[r]`, you cannot tell which half is sorted — safely shrink `l += 1; r -= 1` and continue.
  - **Find Minimum in Rotated (LC 153):** Compare `nums[mid]` vs **`nums[r]`** (not `nums[l]`, which fails on unrotated arrays!): if `nums[mid] > nums[r]: l = mid + 1` else `r = mid`.
  - **Peak Element (LC 162):** Compare `nums[mid]` vs `nums[mid + 1]`. If ascending (`<`), a peak *must* exist to the right (`l = mid + 1`); else `r = mid`.
  - **Single Element Parity (LC 540):** Before the single element, pairs sit at `(even, odd)`, so `mid` and `mid ^ 1` are equal! If `nums[mid] == nums[mid ^ 1]`, the single element is to the right (`l = mid + 1`); else `r = mid`.
- **Common Pitfalls:** Using `<` instead of `<=` in `nums[l] <= nums[mid]` (fails when `l == mid` on 2-element slices); comparing `nums[mid]` with `nums[l]` in *Find Minimum* (breaks when array is not rotated).
- **Problems:**
  - [LeetCode 33 - Search in Rotated Sorted Array](./LeetCode%2033%20-%20Search%20in%20Rotated%20Sorted%20Array.md) *(Medium)* — Identify sorted half and check if `target` lies inside it.
  - [LeetCode 81 - Search in Rotated Sorted Array II](./LeetCode%2081%20-%20Search%20in%20Rotated%20Sorted%20Array%20II.md) *(Medium)* — Shrink `l += 1, r -= 1` when `nums[l] == nums[mid] == nums[r]`.
  - [LeetCode 153 - Find Minimum in Rotated Sorted Array](./LeetCode%20153%20-%20Find%20Minimum%20in%20Rotated%20Sorted%20Array.md) *(Medium)* — Compare `nums[mid]` vs `nums[r]` to locate the cliff.
  - [LeetCode 162 - Find Peak Element](./LeetCode%20162%20-%20Find%20Peak%20Element.md) *(Medium)* — Follow the ascending slope (`nums[mid] < nums[mid + 1]`).
  - [LeetCode 540 - Single Element in a Sorted Array](./LeetCode%20540%20-%20Single%20Element%20in%20a%20Sorted%20Array.md) *(Medium)* — Pair parity check (`mid ^ 1`) to find where alignment breaks.

---

### Pattern 3: 2D Matrix Search
- **Core Idea:** Match the algorithm to the matrix sorting invariant.
- **Short Notes & Techniques by Variety:**
  - **Row-Major Globally Sorted (LC 74):** `matrix[r][c]` is strictly increasing in row-major order. Map `mid` to `(mid // N, mid % N)` for $O(\log(MN))$.
  - **Row-Sorted & Col-Sorted Only (LC 240):** Start at **top-right** `(0, N - 1)` (or bottom-left). If `val > target`, eliminate entire column (`c -= 1`); if `val < target`, eliminate entire row (`r += 1`). Runs in $O(M + N)$.
- **Problems:**
  - [LeetCode 74 - Search a 2D Matrix](./LeetCode%2074%20-%20Search%20a%202D%20Matrix.md) *(Medium)* — Virtual 1D coordinate mapping.
  - [LeetCode 240 - Search a 2D Matrix II](./LeetCode%20240%20-%20Search%20a%202D%20Matrix%20II.md) *(Medium)* — Top-right staircase elimination.

---

### Pattern 4: Binary Search on Answer Space (Monotonic Predicate)
- **Core Idea:** Instead of searching an index, binary search the **answer value `mid`** in `[min_possible, max_possible]` and write an $O(N)$ greedy `feasible(mid)` check.
- **Short Notes & Techniques by Variety:**
  - **Tightening Bounds:**
    - *Koko Eating Bananas:* `[1, max(piles)]`; hours needed = `sum((p + mid - 1) // mid for p in piles)`.
    - *Capacity to Ship / Split Array Largest Sum:* `[max(weights), sum(weights)]` (**must** start at `max(weights)`, otherwise a single item cannot fit!).
  - **Greedy Feasibility Check:** Greedily pack as many items into the current day/subarray as possible without exceeding `mid`; increment `groups += 1` on overflow and check `groups <= limit`.
- **Common Pitfalls:** Setting `l = 0` or `l = min(weights)` instead of `max(weights)` in *Capacity to Ship* / *Split Array*; using floating-point `math.ceil(p / mid)` instead of integer `(p + mid - 1) // mid`.
- **Template:**
  ```python
  l, r = low_bound, high_bound
  while l < r:
      mid = (l + r) // 2
      if feasible(mid):
          r = mid
      else:
          l = mid + 1
  return l
  ```
- **Problems:**
  - [LeetCode 875 - Koko Eating Bananas](./LeetCode%20875%20-%20Koko%20Eating%20Bananas.md) *(Medium)* — Search eating speed $k \in [1, \max(\text{piles})]$.
  - [LeetCode 1011 - Capacity To Ship Packages Within D Days](./LeetCode%201011%20-%20Capacity%20To%20Ship%20Packages%20Within%20D%20Days.md) *(Medium)* — Search ship capacity in $[\max(w), \sum w]$.
  - [LeetCode 410 - Split Array Largest Sum](./LeetCode%20410%20-%20Split%20Array%20Largest%20Sum.md) *(Hard)* — Minimize max subarray sum across $\le K$ splits.

---

### Pattern 5: Partition, Patience Sorting & Inverse CDF
- **Core Idea:** Binary search over a **cut index**, **Patience Sorting tails**, or **prefix-sum weights**.
- **Short Notes & Techniques by Variety:**
  - **Median of Two Sorted Arrays (LC 4):** Always binary search on the **smaller** array `A` (`len(A) <= len(B)`). Cut `i` in `A` forces `j = (m + n + 1) // 2 - i` in `B`. Valid partition iff `A_left <= B_right and B_left <= A_right` (use `±inf` sentinels for out-of-bounds).
  - **$O(N \log N)$ LIS (LC 300):** Maintain `tails` (smallest tail of an increasing subsequence of length `i + 1`). For each `x`, find `idx = bisect_left(tails, x)` (use `bisect_right` for *non-decreasing*!). Replace `tails[idx] = x` or append. Note: `len(tails)` is the exact LIS length, though `tails` itself may not be a valid subsequence.
  - **Weighted Random Pick (LC 528):** Build prefix sums `P`, draw `target = random.randint(1, P[-1])`, and return `bisect_left(P, target)`.
- **Problems:**
  - [LeetCode 4 - Median of Two Sorted Arrays](./LeetCode%204%20-%20Median%20of%20Two%20Sorted%20Arrays.md) *(Hard)* — Binary search partition on the smaller array in $O(\log(\min(M, N)))$.
  - [LeetCode 300 - Longest Increasing Subsequence](./LeetCode%20300%20-%20Longest%20Increasing%20Subsequence.md) *(Medium)* — Patience sorting `tails` array + `bisect_left`.
  - [LeetCode 528 - Random Pick with Weight](./LeetCode%20528%20-%20Random%20Pick%20with%20Weight.md) *(Medium)* — Prefix sum + binary search (inverse CDF).

---

## 4. Quick-Reference Variety Matrix

| If You See... | Use This Technique | Key Detail |
| :--- | :--- | :--- |
| First / Last occurrence | `lower_bound` (`r = mid`) / `upper_bound` | Watch `mid = (l+r+1)//2` if `l = mid` |
| Rotated sorted array | Check `nums[l] <= nums[mid]` | Shrink `l+=1, r-=1` on all-equal dupes |
| Minimize max / Maximize min | Answer-space BS + greedy `feasible(mid)` | Start `l = max(nums)` for partitioning |
| $O(N \log N)$ LIS | Patience Sorting `tails` + `bisect_left` | `bisect_right` for non-decreasing |

---

## 5. Cross-Chapter Bridges & Tradeoffs
- **Binary Search on Answer vs. DP:** *Split Array Largest Sum* (LC 410) takes $O(N \log(\sum w))$ via Binary Search + Greedy, vs. $O(K N^2)$ in [12. Dynamic Programming](../12.%20Dynamic%20Programming/pattern.md).