# Chapter 06: Binary Search — Pattern Guide

> **Navigation:** [← Queue](../05.%20Queue/pattern.md) | [Coding Home](../README.md) | [Masterclass Index](../Coding%20-%20LeetCode%20Masterclass%20Index.md) | [Next: Linked List →](../07.%20Linked%20List/pattern.md)

---

## 1. Core Intuition & When to Reach for This Chapter

Binary Search is not just for finding a number in a sorted array—it works on **any monotonic predicate `P(x)`** that transitions from `False` to `True` (or `True` to `False`) once. Each midpoint comparison eliminates half of the remaining search space, giving $O(\log N)$ or $O(N \log(\text{Range}))$ solutions.

**Reach for Binary Search when you see:**
- **Sorted** or **rotated-sorted** arrays, or **2D sorted matrices**.
- **"Find the minimum/maximum feasible X"** (*Koko Eating Bananas*, *Capacity to Ship*, *Split Array Largest Sum*).
- **First / Last occurrence**, **peak element**, or **$O(N \log N)$ LIS**.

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

## 3. Sub-Patterns, Templates & Chapter Problems

### Pattern 1: Standard, Lower/Upper Bound & Timestamp Search
- **Core Idea:** Use closed `[l, r]` or half-open `[l, r)` invariants consistently. To find the **leftmost** `True` (`lower_bound`), store `ans = mid` and shrink `r = mid - 1`; for **rightmost** `True`, shrink `l = mid + 1`.
- **Problems:**
  - [LeetCode 704 - Binary Search](./LeetCode%20704%20-%20Binary%20Search.md) *(Easy)* — Foundational closed-interval search.
  - [LeetCode 35 - Search Insert Position](./LeetCode%2035%20-%20Search%20Insert%20Position.md) *(Easy)* — Lower bound invariant (`first >= target`).
  - [LeetCode 34 - Find First and Last Position of Element in Sorted Array](./LeetCode%2034%20-%20Find%20First%20and%20Last%20Position%20of%20Element%20in%20Sorted%20Array.md) *(Medium)* — Dual boundary-biased binary search.
  - [LeetCode 981 - Time Based Key-Value Store](./LeetCode%20981%20-%20Time%20Based%20Key-Value%20Store.md) *(Medium)* — Hash map + floor binary search on timestamps.

### Pattern 2: Rotated Sorted, Inflection & Peak / Parity Search
- **Core Idea:** Even when rotated or unsorted with a local property, **one half is always sorted** (or has a guaranteed upward slope). Check which half is sorted (`nums[l] <= nums[mid]`) or compare `nums[mid]` with `nums[mid + 1]` / parity index `mid ^ 1`.
- **Problems:**
  - [LeetCode 33 - Search in Rotated Sorted Array](./LeetCode%2033%20-%20Search%20in%20Rotated%20Sorted%20Array.md) *(Medium)* — Identify sorted half and check if `target` lies inside it.
  - [LeetCode 81 - Search in Rotated Sorted Array II](./LeetCode%2081%20-%20Search%20in%20Rotated%20Sorted%20Array%20II.md) *(Medium)* — Shrink `l += 1, r -= 1` when `nums[l] == nums[mid] == nums[r]`.
  - [LeetCode 153 - Find Minimum in Rotated Sorted Array](./LeetCode%20153%20-%20Find%20Minimum%20in%20Rotated%20Sorted%20Array.md) *(Medium)* — Compare `nums[mid]` vs `nums[r]` to locate the cliff.
  - [LeetCode 162 - Find Peak Element](./LeetCode%20162%20-%20Find%20Peak%20Element.md) *(Medium)* — Follow the ascending slope (`nums[mid] < nums[mid + 1]`).
  - [LeetCode 540 - Single Element in a Sorted Array](./LeetCode%20540%20-%20Single%20Element%20in%20a%20Sorted%20Array.md) *(Medium)* — Pair parity check (`mid ^ 1`) to find where alignment breaks.

### Pattern 3: 2D Matrix Search
- **Core Idea:** If rows are strictly sorted end-to-end, treat the $M \times N$ matrix as a virtual 1D array (`r, c = mid // N, mid % N`) in $O(\log(MN))$. If only rows and columns are individually sorted, start at the **top-right corner** (saddleback staircase search) in $O(M + N)$.
- **Problems:**
  - [LeetCode 74 - Search a 2D Matrix](./LeetCode%2074%20-%20Search%20a%202D%20Matrix.md) *(Medium)* — Virtual 1D coordinate mapping.
  - [LeetCode 240 - Search a 2D Matrix II](./LeetCode%20240%20-%20Search%20a%202D%20Matrix%20II.md) *(Medium)* — Top-right staircase elimination.

### Pattern 4: Binary Search on Answer Space (Monotonic Predicate)
- **Core Idea:** Instead of searching an index, binary search the **answer value `mid`** in `[min_possible, max_possible]` and write an $O(N)$ greedy `can_finish(mid)` feasibility check.
- **Trigger Signals:** *"Minimum capacity / speed to finish within $D$ days / $H$ hours"*, *"minimize the largest subarray sum"*.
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

### Pattern 5: Partition, Patience Sorting & Inverse CDF
- **Core Idea:** Binary search over a **cut index** (`i` in smaller array implies `j = half - i` in larger), over **Patience Sorting tails** for $O(N \log N)$ LIS, or over **prefix-sum weights** for weighted random sampling.
- **Problems:**
  - [LeetCode 4 - Median of Two Sorted Arrays](./LeetCode%204%20-%20Median%20of%20Two%20Sorted%20Arrays.md) *(Hard)* — Binary search partition on the smaller array in $O(\log(\min(M, N)))$.
  - [LeetCode 300 - Longest Increasing Subsequence](./LeetCode%20300%20-%20Longest%20Increasing%20Subsequence.md) *(Medium)* — Patience sorting `tails` array + `bisect_left`.
  - [LeetCode 528 - Random Pick with Weight](./LeetCode%20528%20-%20Random%20Pick%20with%20Weight.md) *(Medium)* — Prefix sum + binary search (inverse CDF).

---

## 4. Cross-Chapter Bridges & Tradeoffs
- **Binary Search on Answer vs. DP:** *Split Array Largest Sum* (LC 410) takes $O(N \log(\sum w))$ via Binary Search + Greedy, vs. $O(K N^2)$ in [12. Dynamic Programming](../12.%20Dynamic%20Programming/pattern.md).
