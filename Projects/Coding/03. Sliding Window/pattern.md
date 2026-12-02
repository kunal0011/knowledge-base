# Chapter 03: Sliding Window — Pattern Guide

> **Navigation:** [← Two Pointers](../02.%20Two%20Pointers/pattern.md) | [Coding Home](../README.md) | [Masterclass Index](../Coding%20-%20LeetCode%20Masterclass%20Index.md) | [Next: Stack →](../04.%20Stack/pattern.md)

---

## 1. Core Intuition & When to Reach for This Chapter

Sliding Window maintains a **contiguous subarray or substring `[l, r]`** and updates its state incrementally as `r` expands and `l` contracts. Because each element enters and leaves the window at most once, $O(N^2)$ subarray enumeration collapses to $O(N)$.

**Reach for Sliding Window when you see:**
- *"Contiguous subarray / substring"* + *"longest / shortest / count / max average"*.
- A **monotonic constraint**: expanding the window makes a sum/count strictly larger (or harder to satisfy), and shrinking restores validity. *(Note: if negative numbers break monotonicity, use Prefix Sum + HashMap or a Monotonic Deque!)*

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

## 3. Sub-Patterns, Templates & Chapter Problems

### Pattern 1: Fixed-Size Sliding Window (Size $K$)
- **Core Idea:** Slide `[i - k + 1, i]` one step at a time: add `nums[i]`, remove `nums[i - k]`, and check the invariant once `i >= k - 1`. Includes rolling hashes and anagram frequency matching.
- **Trigger Signals:** *"Subarray of size $K$"*, *"all anagrams / permutations of length $K$"*, *"repeated $K$-length DNA"*.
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

### Pattern 2: Dynamic Expand-Shrink (Longest Valid Window)
- **Core Idea:** Expand `r`; while the window violates the constraint (e.g., $> K$ distinct chars, $> K$ flips, or `len - max_freq > k`), shrink `l += 1` until valid again, then update `ans = max(ans, r - l + 1)`.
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

### Pattern 3: Dynamic Shrink-While-Valid (Shortest Valid Window / Subarray Counting)
- **Core Idea:** Expand `r` until the window *satisfies* the target condition, then **shrink `l` as much as possible while still valid** to minimize `r - l + 1`. For counting subarrays with product $< K$ or sum $< K$, each valid `[l, r]` contributes `r - l + 1` subarrays ending at `r`.
- **Problems:**
  - [LeetCode 209 - Minimum Size Subarray Sum](./LeetCode%20209%20-%20Minimum%20Size%20Subarray%20Sum.md) *(Medium)* — Shrink while `window_sum >= target`.
  - [LeetCode 76 - Minimum Window Substring](./LeetCode%2076%20-%20Minimum%20Window%20Substring.md) *(Hard)* — Track `formed == required` char counts.
  - [LeetCode 2260 - Minimum Consecutive Cards to Pick Up](./LeetCode%202260%20-%20Minimum%20Consecutive%20Cards%20to%20Pick%20Up.md) *(Medium)* — Min distance between equal values via last-seen map.
  - [LeetCode 3095 - Shortest Subarray With OR at Least K I](./LeetCode%203095%20-%20Shortest%20Subarray%20With%20OR%20at%20Least%20K%20I.md) *(Easy)* — Bit-count window for bitwise OR $\ge K$.
  - [LeetCode 713 - Subarray Product Less Than K](./LeetCode%20713%20-%20Subarray%20Product%20Less%20Than%20K.md) *(Medium)* — Add `r - l + 1` per step while `prod < k`.
  - [LeetCode 1358 - Number of Substrings Containing All Three Characters](./LeetCode%201358%20-%20Number%20of%20Substrings%20Containing%20All%20Three%20Characters.md) *(Medium)* — Add `1 + min(last_a, last_b, last_c)` or `len - r` on shrink.
  - [LeetCode 413 - Arithmetic Slices](./LeetCode%20413%20-%20Arithmetic%20Slices.md) *(Medium)* — Count contiguous constant-difference slices.

### Pattern 4: "Exact $K$" via `AtMost(K) - AtMost(K - 1)`
- **Core Idea:** Standard sliding window cannot directly count subarrays with *exactly* $K$ distinct items or *exact* sum $K$ because both expanding and shrinking can break exactness. Instead, compute `atMost(K) - atMost(K - 1)`.
- **Problems:**
  - [LeetCode 992 - Subarrays with K Different Integers](./LeetCode%20992%20-%20Subarrays%20with%20K%20Different%20Integers.md) *(Hard)* — `atMost(k) - atMost(k - 1)`.
  - [LeetCode 1248 - Count Number of Nice Subarrays](./LeetCode%201248%20-%20Count%20Number%20of%20Nice%20Subarrays.md) *(Medium)* — `atMost(k odds) - atMost(k - 1 odds)`.
  - [LeetCode 930 - Binary Subarrays With Sum](./LeetCode%20930%20-%20Binary%20Subarrays%20With%20Sum.md) *(Medium)* — `atMost(goal) - atMost(goal - 1)` (or Prefix Sum + HashMap).

### Pattern 5: Monotonic Deque & Ordered/Bucket Windows
- **Core Idea:** When you need the **min/max** inside a sliding window—or when **negative numbers** break sum monotonicity—maintain a monotonic deque of candidate indices (or buckets / balanced BST for value-difference constraints).
- **Problems:**
  - [LeetCode 239 - Sliding Window Maximum](./LeetCode%20239%20-%20Sliding%20Window%20Maximum.md) *(Hard)* — Monotonic decreasing deque.
  - [LeetCode 1438 - Longest Continuous Subarray With Absolute Diff Less Than or Equal to Limit](./LeetCode%201438%20-%20Longest%20Continuous%20Subarray%20With%20Absolute%20Diff%20Less%20Than%20or%20Equal%20to%20Limit.md) *(Medium)* — Dual monotonic deques (max & min).
  - [LeetCode 862 - Shortest Subarray with Sum at Least K](./LeetCode%20862%20-%20Shortest%20Subarray%20with%20Sum%20at%20Least%20K.md) *(Hard)* — Prefix sums + monotonic increasing deque (handles negatives!).
  - [LeetCode 220 - Contains Duplicate III](./LeetCode%20220%20-%20Contains%20Duplicate%20III.md) *(Hard)* — Value-bucketed sliding window of width `valueDiff + 1`.
  - [LeetCode 594 - Longest Harmonious Subsequence](./LeetCode%20594%20-%20Longest%20Harmonious%20Subsequence.md) *(Easy)* — Frequency map (or sort + window with `max - min == 1`).

### Pattern 6: Inverted / Complementary Window
- **Core Idea:** Picking elements from the *left and right ends* to hit a target is equivalent to finding the **complementary middle subarray** of size $N - K$ (or sum $\text{total} - X$) using a standard sliding window!
- **Problems:**
  - [LeetCode 1423 - Maximum Points You Can Obtain from Cards](./LeetCode%201423%20-%20Maximum%20Points%20You%20Can%20Obtain%20from%20Cards.md) *(Medium)* — Minimize middle subarray of size `n - k`.
  - [LeetCode 1658 - Minimum Operations to Reduce X to Zero](./LeetCode%201658%20-%20Minimum%20Operations%20to%20Reduce%20X%20to%20Zero.md) *(Medium)* — Maximize middle subarray with sum `total - x`.
  - [LeetCode 658 - Find K Closest Elements](./LeetCode%20658%20-%20Find%20K%20Closest%20Elements.md) *(Medium)* — Fixed-$K$ window positioned via binary search.

---

## 4. Cross-Chapter Bridges & Tradeoffs
- **Sliding Window vs. Prefix Sum + HashMap:** Sliding Window gives $O(1)$ space on non-negative arrays; if negatives exist, use [LC 560](../01.%20Arrays%20%26%20Hashing/LeetCode%20560%20-%20Subarray%20Sum%20Equals%20K.md) or Monotonic Deque ([05. Queue](../05.%20Queue/pattern.md)).
