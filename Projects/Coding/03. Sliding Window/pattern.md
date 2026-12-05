# Chapter 03: Sliding Window — Pattern Guide

> **Navigation:** [← Two Pointers](../02.%20Two%20Pointers/pattern.md) | [Coding Home](../README.md) | [Masterclass Index](../Coding%20-%20LeetCode%20Masterclass%20Index.md) | [Next: Stack →](../04.%20Stack/pattern.md)

---

## 1. Core Intuition & Complexity Cheat Sheet

Sliding Window maintains a **contiguous subarray or substring `[l, r]`** and updates its state incrementally as `r` expands and `l` contracts. Because each element enters and leaves the window at most once, $O(N^2)$ subarray enumeration collapses to $O(N)$.

**Reach for Sliding Window when you see:**
- *"Contiguous subarray / substring"* + *"longest / shortest / count / max average"*.
- A **monotonic constraint**: expanding the window makes a sum/count strictly larger (or harder to satisfy), and shrinking restores validity. *(Note: if negative numbers break monotonicity, use Prefix Sum + HashMap or a Monotonic Deque!)*

| Window Variety | When to Update `ans` | Loop Structure |
| :--- | :--- | :--- |
| Fixed-Size $K$ | Once `r >= k - 1` | Add `r`, remove `r - k`, update |
| Longest Valid | **Outside** the `while not valid()` shrink loop | Expand `r`, shrink `l` until valid, `max(ans, r-l+1)` |
| Shortest Valid | **Inside** the `while valid()` shrink loop | Expand `r`, while valid `min(ans, r-l+1)` & shrink `l` |
| Exact $K$ Count | Subtraction of two `atMost` passes | `atMost(K) - atMost(K - 1)` |
| Window Min/Max | After popping out-of-window front & worse back | Monotonic Deque storing **indices** |

---

## 2. Pattern Ideation & Decision Flowchart

```mermaid
flowchart TD
    A["Contiguous Subarray / Substring"] --> B{"Is window size K<br/>fixed?"}
    B -- "Yes (size = K)" --> P1["Pattern 1: Fixed-Size Window"]
    B -- "No (variable size)" --> C{"What is the goal?"}
    C -- "Longest valid window" --> P2["Pattern 2: Dynamic Expand-Shrink (Max Length)"]
    C -- "Shortest valid window" --> P3["Pattern 3: Dynamic Shrink-While-Valid (Min Length)"]
    C -- "Count subarrays with EXACTLY K" --> P4["Pattern 4: AtMost(K) - AtMost(K-1) Reduction"]
    C -- "Window min/max or negative sums" --> P5["Pattern 5: Monotonic Deque / Bucket / Ordered Set"]
    C -- "Invert ends-removal / circular" --> P6["Pattern 6: Inverted Complementary Window"]
```

---

## 3. Sub-Patterns, Short Notes, Techniques & Chapter Problems

### Pattern 1: Fixed-Size Sliding Window (Size $K$)
- **Core Idea:** Slide `[i - k + 1, i]` one step at a time: add `nums[i]`, remove `nums[i - k]`, and check the invariant once `i >= k - 1`.
- **Short Notes & Techniques by Variety:**
  - **26-Char `matches` Counter:** Maintain `matches` (how many of the 26 letters currently match target frequency) to check anagram equality in $O(1)$ per slide instead of comparing two 26-element arrays.
  - **Word-Chunked Offsets (LC 30):** When matching concatenations of words of length `L`, run `L` separate sliding windows starting at `0, 1, ..., L - 1` and step by `L` each time.
  - **Circular Array Window (LC 2134):** Concatenate `nums + nums` (or index `% n`) and slide a fixed window of size `total_ones`; `min_swaps = total_ones - max_ones_in_window`.
  - **Rolling Hash / Bitmask (LC 187):** Encode `A, C, G, T` as `00, 01, 10, 11` into a 20-bit integer; slide via `mask = ((mask << 2) | code) & ((1 << 20) - 1)`.
  - **Key Insight for LC 1297:** A longer substring can never occur *more* frequently than its prefix of length `minSize`, so only slide a fixed window of size `minSize`!
- **Common Pitfalls:** Returning `sum / k` using integer division; forgetting to handle `len(s) < len(p)` before initializing fixed windows.
- **Template:**
  ```python
  win_sum = 0
  best = float("-inf")
  for r, x in enumerate(nums):
      win_sum += x
      if r >= k:
          win_sum -= nums[r - k]
      if r >= k - 1:
          best = max(best, win_sum)
  ```
- **Problems:**
  - [LeetCode 643 - Maximum Average Subarray I](./LeetCode%20643%20-%20Maximum%20Average%20Subarray%20I.md) *(Easy)* — Running sum of size $K$.
  - [LeetCode 1343 - Number of Sub-arrays of Size K and Average Greater than or Equal to Threshold](./LeetCode%201343%20-%20Number%20of%20Sub-arrays%20of%20Size%20K%20and%20Average%20Greater%20than%20or%20Equal%20to%20Threshold.md) *(Medium)* — Sum $\ge k \times \text{threshold}$.
  - [LeetCode 1456 - Maximum Number of Vowels in a Substring of Given Length](./LeetCode%201456%20-%20Maximum%20Number%20of%20Vowels%20in%20a%20Substring%20of%20Given%20Length.md) *(Medium)* — Vowel count in fixed window $K$.
  - [LeetCode 1052 - Grumpy Bookstore Owner](./LeetCode%201052%20-%20Grumpy%20Bookstore%20Owner.md) *(Medium)* — Baseline satisfied + max grumpy-window gain.
  - [LeetCode 438 - Find All Anagrams in a String](./LeetCode%20438%20-%20Find%20All%20Anagrams%20in%20a%20String.md) *(Medium)* — Fixed frequency array comparison.
  - [LeetCode 567 - Permutation in String](./LeetCode%20567%20-%20Permutation%20in%20String.md) *(Medium)* — Fixed frequency match.
  - [LeetCode 30 - Substring with Concatenation of All Words](./LeetCode%2030%20-%20Substring%20with%20Concatenation%20of%20All%20Words.md) *(Hard)* — Word-chunked fixed window across `word_len` offsets.
  - [LeetCode 187 - Repeated DNA Sequences](./LeetCode%20187%20-%20Repeated%20DNA%20Sequences.md) *(Medium)* — Fixed length-10 rolling hash / 20-bit bitmask.
  - [LeetCode 1297 - Maximum Number of Occurrences of a Substring](./LeetCode%201297%20-%20Maximum%20Number%20of%20Occurrences%20of%20a%20Substring.md) *(Medium)* — Key insight: only check `minSize`!
  - [LeetCode 219 - Contains Duplicate II](./LeetCode%20219%20-%20Contains%20Duplicate%20II.md) *(Easy)* — Distance-$K$ hash set window.
  - [LeetCode 2134 - Minimum Swaps to Group All 1’s Together II](./LeetCode%202134%20-%20Minimum%20Swaps%20to%20Group%20All%201%E2%80%99s%20Together%20II.md) *(Medium)* — Circular fixed window of size `total_ones`.
  - [LeetCode 3191 - Minimum Operations to Make Binary Array Elements Equal to One I](./LeetCode%203191%20-%20Minimum%20Operations%20to%20Make%20Binary%20Array%20Elements%20Equal%20to%20One%20I.md) *(Medium)* — Greedy left-to-right 3-bit flip window.

---

### Pattern 2: Dynamic Expand-Shrink (Longest Valid Window)
- **Core Idea:** Expand `r`; while the window violates the constraint, shrink `l += 1` until valid again, then update `ans = max(ans, r - l + 1)`.
- **Short Notes & Techniques by Variety:**
  - **Last-Seen Jump (LC 3):** Instead of shrinking `l` step-by-step, jump `l = max(l, last_seen[ch] + 1)` in $O(1)$. Note the `max(l, ...)` so `l` never moves backward!
  - **Non-Shrinking Window Trick (LC 424, LC 1004):** In *Character Replacement*, `max_freq` does **not** need to be recomputed when shrinking! Why? A new window can only beat `ans` if `max_freq` *exceeds* its historical best; keeping historical `max_freq` and replacing `while` with `if` maintains the exact max window length in $O(N)$ without a 26-char scan.
  - **Restoring Monotonicity (LC 395):** *"At least $K$ repeating chars"* is non-monotonic on its own. Fix the exact number of unique characters $U \in [1..26]$ allowed in the window; for each fixed $U$, monotonicity is restored!
- **Common Pitfalls:** Deleting key from `freq` map only when `freq[x] == 0` (forgetting `del freq[x]` leaves `len(freq)` inflated); moving `l` backward in LC 3 without `max(l, ...)`.
- **Template:**
  ```python
  l = ans = 0
  for r, x in enumerate(nums):
      add(x)
      while not valid():
          remove(nums[l])
          l += 1
      ans = max(ans, r - l + 1)
  ```
- **Problems:**
  - [LeetCode 3 - Longest Substring Without Repeating Characters](./LeetCode%203%20-%20Longest%20Substring%20Without%20Repeating%20Characters.md) *(Medium)* — Jump `l` via last-seen index map.
  - [LeetCode 159 - Longest Substring with At Most Two Distinct Characters](./LeetCode%20159%20-%20Longest%20Substring%20with%20At%20Most%20Two%20Distinct%20Characters.md) *(Medium)* — `len(freq) <= 2`.
  - [LeetCode 340 - Longest Substring with At Most K Distinct Characters](./LeetCode%20340%20-%20Longest%20Substring%20with%20At%20Most%20K%20Distinct%20Characters.md) *(Medium)* — `len(freq) <= k`.
  - [LeetCode 904 - Fruit Into Baskets](./LeetCode%20904%20-%20Fruit%20Into%20Baskets.md) *(Medium)* — At most 2 distinct fruit types.
  - [LeetCode 424 - Longest Repeating Character Replacement](./LeetCode%20424%20-%20Longest%20Repeating%20Character%20Replacement.md) *(Medium)* — `(r - l + 1) - max_freq <= k`.
  - [LeetCode 1004 - Max Consecutive Ones III](./LeetCode%201004%20-%20Max%20Consecutive%20Ones%20III.md) *(Medium)* — At most $K$ zeros inside window.
  - [LeetCode 2024 - Maximize the Confusion of an Exam](./LeetCode%202024%20-%20Maximize%20the%20Confusion%20of%20an%20Exam.md) *(Medium)* — At most $K$ minority chars (`min(T, F) <= k`).
  - [LeetCode 395 - Longest Substring with At Least K Repeating Characters](./LeetCode%20395%20-%20Longest%20Substring%20with%20At%20Least%20K%20Repeating%20Characters.md) *(Medium)* — Fix target unique count $U \in [1..26]$ to restore monotonicity (or Divide & Conquer).
  - [LeetCode 2760 - Longest Even Odd Subarray With Threshold](./LeetCode%202760%20-%20Longest%20Even%20Odd%20Subarray%20With%20Threshold.md) *(Easy)* — Alternating parity + threshold linear scan.

---

### Pattern 3: Dynamic Shrink-While-Valid (Shortest Valid Window / Subarray Counting)
- **Core Idea:** Expand `r` until the window *satisfies* the target condition, then **shrink `l` as much as possible while still valid** to minimize `r - l + 1`.
- **Short Notes & Techniques by Variety:**
  - **Minimum Window (`formed == required`):** In LC 76, track `need = Counter(t)` and `required = len(need)`. Increment `formed` only when `win[c] == need[c]` (exact match, not `>=`), and decrement `formed` when `win[c] < need[c]` during shrink.
  - **Counting Subarrays (`prod < k`):** For positive integers, once `[l, r]` has `prod < k`, every sub-interval ending at `r` (`[l..r], [l+1..r], ..., [r..r]`) is also valid, contributing `r - l + 1` subarrays! Guard `if k <= 1: return 0`.
  - **Bitwise OR Window (LC 3095):** Bitwise OR only increases when adding elements, but you cannot "subtract" bits on shrink. Maintain a 32-element `bit_counts` array; increment bits on `add`, decrement on `remove`, and reconstruct the integer OR from `bit_counts[b] > 0`.
- **Template (Shortest Valid Window):**
  ```python
  l = 0
  best = float("inf")
  for r, x in enumerate(nums):
      add(x)
      while is_valid():
          best = min(best, r - l + 1)
          remove(nums[l])
          l += 1
  return 0 if best == float("inf") else best
  ```
- **Problems:**
  - [LeetCode 209 - Minimum Size Subarray Sum](./LeetCode%20209%20-%20Minimum%20Size%20Subarray%20Sum.md) *(Medium)* — Shrink while `window_sum >= target`.
  - [LeetCode 76 - Minimum Window Substring](./LeetCode%2076%20-%20Minimum%20Window%20Substring.md) *(Hard)* — Track `formed == required` char counts.
  - [LeetCode 2260 - Minimum Consecutive Cards to Pick Up](./LeetCode%202260%20-%20Minimum%20Consecutive%20Cards%20to%20Pick%20Up.md) *(Medium)* — Min distance between equal values via last-seen map.
  - [LeetCode 3095 - Shortest Subarray With OR at Least K I](./LeetCode%203095%20-%20Shortest%20Subarray%20With%20OR%20at%20Least%20K%20I.md) *(Easy)* — Bit-count window for bitwise OR $\ge K$.
  - [LeetCode 713 - Subarray Product Less Than K](./LeetCode%20713%20-%20Subarray%20Product%20Less%20Than%20K.md) *(Medium)* — Add `r - l + 1` per step while `prod < k`.
  - [LeetCode 1358 - Number of Substrings Containing All Three Characters](./LeetCode%201358%20-%20Number%20of%20Substrings%20Containing%20All%20Three%20Characters.md) *(Medium)* — Add `1 + min(last_a, last_b, last_c)` or `len - r` on shrink.
  - [LeetCode 413 - Arithmetic Slices](./LeetCode%20413%20-%20Arithmetic%20Slices.md) *(Medium)* — Count contiguous constant-difference slices.

---

### Pattern 4: "Exact $K$" via `AtMost(K) - AtMost(K - 1)`
- **Core Idea:** Standard sliding window cannot directly count subarrays with *exactly* $K$ distinct items or *exact* sum $K$ because both expanding and shrinking can break exactness. Instead, compute `atMost(K) - atMost(K - 1)`.
- **Short Notes & Techniques:**
  - `atMost(k)` is a standard Pattern 2 window that adds `r - l + 1` at every step `r`.
  - Always guard `if k < 0: return 0` inside `atMost(k)` so `atMost(0 - 1)` cleanly returns `0` (crucial for LC 930 when `goal == 0`!).
- **Problems:**
  - [LeetCode 992 - Subarrays with K Different Integers](./LeetCode%20992%20-%20Subarrays%20with%20K%20Different%20Integers.md) *(Hard)* — `atMost(k) - atMost(k - 1)`.
  - [LeetCode 1248 - Count Number of Nice Subarrays](./LeetCode%201248%20-%20Count%20Number%20of%20Nice%20Subarrays.md) *(Medium)* — `atMost(k odds) - atMost(k - 1 odds)`.
  - [LeetCode 930 - Binary Subarrays With Sum](./LeetCode%20930%20-%20Binary%20Subarrays%20With%20Sum.md) *(Medium)* — `atMost(goal) - atMost(goal - 1)` (or Prefix Sum + HashMap).

---

### Pattern 5: Monotonic Deque & Ordered/Bucket Windows
- **Core Idea:** When you need the **min/max** inside a sliding window—or when **negative numbers** break sum monotonicity—maintain a monotonic deque of candidate indices (or value buckets).
- **Short Notes & Techniques by Variety:**
  - **Sliding Window Max (Decreasing Deque):** Store **indices** in `dq`. Before pushing `i`: (1) pop front if `dq[0] <= i - k` (expired), (2) pop back while `nums[dq[-1]] <= nums[i]` (dominated). Front `nums[dq[0]]` is always the window max.
  - **Shortest Subarray Sum $\ge K$ with Negatives (LC 862):** Compute prefix sums `P`. Maintain a **monotonically increasing deque** of indices: (1) pop front while `P[i] - P[dq[0]] >= k` (valid candidate — update `min_len` and pop because any later `j > i` can only produce a longer subarray with `dq[0]`), (2) pop back while `P[dq[-1]] >= P[i]` (if `P[i] <= P[dq[-1]]`, `dq[-1]` can never beat `i` as a left boundary).
  - **Value-Bucket Window (LC 220):** Map `x` to `bucket_id = x // (valueDiff + 1)` (Python floor division handles negatives!). Check `bucket_id`, `bucket_id - 1`, and `bucket_id + 1`, and evict `nums[i - indexDiff]`'s bucket.
- **Problems:**
  - [LeetCode 239 - Sliding Window Maximum](./LeetCode%20239%20-%20Sliding%20Window%20Maximum.md) *(Hard)* — Monotonic decreasing deque.
  - [LeetCode 1438 - Longest Continuous Subarray With Absolute Diff Less Than or Equal to Limit](./LeetCode%201438%20-%20Longest%20Continuous%20Subarray%20With%20Absolute%20Diff%20Less%20Than%20or%20Equal%20to%20Limit.md) *(Medium)* — Dual monotonic deques (max & min).
  - [LeetCode 862 - Shortest Subarray with Sum at Least K](./LeetCode%20862%20-%20Shortest%20Subarray%20with%20Sum%20at%20Least%20K.md) *(Hard)* — Prefix sums + monotonic increasing deque (handles negatives!).
  - [LeetCode 220 - Contains Duplicate III](./LeetCode%20220%20-%20Contains%20Duplicate%20III.md) *(Hard)* — Value-bucketed sliding window of width `valueDiff + 1`.
  - [LeetCode 594 - Longest Harmonious Subsequence](./LeetCode%20594%20-%20Longest%20Harmonious%20Subsequence.md) *(Easy)* — Frequency map (or sort + window with `max - min == 1`).

---

### Pattern 6: Inverted / Complementary Window
- **Core Idea:** Picking elements from the *left and right ends* to hit a target is equivalent to finding the **complementary middle subarray** of size $N - K$ (or sum $\text{total} - X$) using a standard sliding window!
- **Short Notes & Techniques:**
  - Always check edge cases first: if `target = total - x < 0`, return `-1`; if `target == 0`, return `n` (must take all elements).
  - For LC 1423 (*Card Points*), minimizing the middle window of size `n - k` works in one pass without branching on left vs. right picks.
- **Problems:**
  - [LeetCode 1423 - Maximum Points You Can Obtain from Cards](./LeetCode%201423%20-%20Maximum%20Points%20You%20Can%20Obtain%20from%20Cards.md) *(Medium)* — Minimize middle subarray of size `n - k`.
  - [LeetCode 1658 - Minimum Operations to Reduce X to Zero](./LeetCode%201658%20-%20Minimum%20Operations%20to%20Reduce%20X%20to%20Zero.md) *(Medium)* — Maximize middle subarray with sum `total - x`.
  - [LeetCode 658 - Find K Closest Elements](./LeetCode%20658%20-%20Find%20K%20Closest%20Elements.md) *(Medium)* — Fixed-$K$ window positioned via binary search.

---

## 4. Quick-Reference Variety Matrix

| If You See... | Use This Technique | Complexity |
| :--- | :--- | :--- |
| Fixed length $K$ subarray / anagram | Fixed Window + `matches` counter | $O(N)$ / $O(1)$ |
| Longest subarray with $\le K$ violations | Expand `r`, `while invalid: l += 1`, update `max` | $O(N)$ / $O(K)$ |
| Shortest subarray with $\ge$ target | Expand `r`, `while valid: update min; l += 1` | $O(N)$ / $O(K)$ |
| Count subarrays with **exact** $K$ | `atMost(K) - atMost(K - 1)` | $O(N)$ / $O(K)$ |
| Window max/min or sum $\ge K$ w/ negatives | Monotonic Deque (storing indices) | $O(N)$ / $O(K)$ |
| Take from both ends to reach target | Invert to middle window (`total - X`) | $O(N)$ / $O(1)$ |

---

## 5. Cross-Chapter Bridges & Tradeoffs
- **Sliding Window vs. Prefix Sum + HashMap:** Sliding Window gives $O(1)$ space on non-negative arrays; if negatives exist, use [LC 560](../01.%20Arrays%20%26%20Hashing/LeetCode%20560%20-%20Subarray%20Sum%20Equals%20K.md) or Monotonic Deque ([05. Queue](../05.%20Queue/pattern.md)).