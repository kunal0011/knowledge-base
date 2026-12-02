# Chapter 13: Greedy — Pattern Guide

> **Navigation:** [← Dynamic Programming](../12.%20Dynamic%20Programming/pattern.md) | [Coding Home](../README.md) | [Masterclass Index](../Coding%20-%20LeetCode%20Masterclass%20Index.md) | [Next: Bit Manipulation →](../14.%20Bit%20Manipulation/pattern.md)

---

## 1. Core Intuition & When to Reach for This Chapter

A Greedy algorithm makes the **locally optimal choice** at each step and never backtracks. It only works when an **Exchange Argument** or **Greedy Stays Ahead** proof guarantees that local optimality leads to global optimality.

---

## 2. Pattern Ideation & Decision Flowchart

```mermaid
flowchart TD
    A["Greedy Problem"] --> B{"Intervals or<br/>reachability jumps?"}
    B -- "Non-overlapping / Arrows / Stitching" --> P1["Pattern 1: Interval Scheduling & Reachability"]
    A --> C{"Sorting + custom comparator<br/>or two pointers?"}
    C -- "Yes" --> P2["Pattern 2: Greedy Sorting & Two-Pointer Pairing"]
    A --> D{"Monotonic stack /<br/>lexicographical digits?"}
    D -- "Yes" --> P3["Pattern 3: Greedy Monotonic Stack & Digits"]
    A --> E{"Frequency / Heap /<br/>Matrix / Balance?"}
    E -- "Yes" --> P4["Pattern 4: Frequency, Heap, Two-Pass & Range Tracking"]
```

---

## 3. Sub-Patterns, Templates & Chapter Problems

### Pattern 1: Interval Scheduling, Merging & Reachability Frontier
- **Core Idea:** To maximize non-overlapping intervals, **sort by end time** (earliest finish leaves maximum room for the rest). For *Jump Game / Video Stitching*, track the **farthest reachable right boundary** `farthest` within the current step range.
- **Problems:**
  - [LeetCode 435 - Non-overlapping Intervals](./LeetCode%20435%20-%20Non-overlapping%20Intervals.md) *(Medium)* — Sort by `end` time, count overlaps to remove.
  - [LeetCode 452 - Minimum Number of Arrows to Burst Balloons](./LeetCode%20452%20-%20Minimum%20Number%20of%20Arrows%20to%20Burst%20Balloons.md) *(Medium)* — Sort by `end`, shoot at `end`.
  - [LeetCode 646 - Maximum Length of Pair Chain](./LeetCode%20646%20-%20Maximum%20Length%20of%20Pair%20Chain.md) *(Medium)* — Sort by `end` time.
  - [LeetCode 252 - Meeting Rooms](./LeetCode%20252%20-%20Meeting%20Rooms.md) *(Easy)* — Sort by `start`, check adjacent overlap.
  - [LeetCode 57 - Insert Interval](./LeetCode%2057%20-%20Insert%20Interval.md) *(Medium)* — Three-phase linear interval merge.
  - [LeetCode 1353 - Maximum Number of Events That Can Be Attended](./LeetCode%201353%20-%20Maximum%20Number%20of%20Events%20That%20Can%20Be%20Attended.md) *(Medium)* — Earliest Deadline First (Min-Heap of active `end` days).
  - [LeetCode 55 - Jump Game](./LeetCode%2055%20-%20Jump%20Game.md) *(Medium)* — Maintain `max_reach`.
  - [LeetCode 45 - Jump Game II](./LeetCode%2045%20-%20Jump%20Game%20II.md) *(Medium)* — Implicit BFS range expansion (`curr_end`, `farthest`).
  - [LeetCode 1024 - Video Stitching](./LeetCode%201024%20-%20Video%20Stitching.md) *(Medium)* — Identical to Jump Game II over intervals.
  - [LeetCode 763 - Partition Labels](./LeetCode%20763%20-%20Partition%20Labels.md) *(Medium)* — Expand `end = max(end, last[c])` until `i == end`.
  - [LeetCode 769 - Max Chunks To Make Sorted](./LeetCode%20769%20-%20Max%20Chunks%20To%20Make%20Sorted.md) *(Medium)* — Cut whenever `running_max == i`.
  - [LeetCode 330 - Patching Array](./LeetCode%20330%20-%20Patching%20Array.md) *(Hard)* — Double coverage `[1, miss)` when `nums[i] > miss`.

### Pattern 2: Greedy Sorting, Custom Comparators & Two-Pointer Pairing
- **Core Idea:** Sort so extreme elements pair optimally (heaviest + lightest in Boats, largest digits first via string comparator `a + b > b + a`, or height desc + `k` asc for Queue Reconstruction).
- **Problems:**
  - [LeetCode 11 - Container With Most Water](./LeetCode%2011%20-%20Container%20With%20Most%20Water.md) *(Medium)* — Always move the shorter wall inward.
  - [LeetCode 881 - Boats to Save People](./LeetCode%20881%20-%20Boats%20to%20Save%20People.md) *(Medium)* — Pair heaviest with lightest if `<= limit`.
  - [LeetCode 611 - Valid Triangle Number](./LeetCode%20611%20-%20Valid%20Triangle%20Number.md) *(Medium)* — Sort + inward pointers for `a + b > c`.
  - [LeetCode 680 - Valid Palindrome II](./LeetCode%20680%20-%20Valid%20Palindrome%20II.md) *(Easy)* — On first mismatch, try skipping `l` or `r`.
  - [LeetCode 44 - Wildcard Matching](./LeetCode%2044%20-%20Wildcard%20Matching.md) *(Hard)* — Greedy `*` backtracking pointers (`star_idx`, `match_idx`).
  - [LeetCode 581 - Shortest Unsorted Continuous Subarray](./LeetCode%20581%20-%20Shortest%20Unsorted%20Continuous%20Subarray.md) *(Medium)* — Left/right monotonic extremes sweep.
  - [LeetCode 179 - Largest Number](./LeetCode%20179%20-%20Largest%20Number.md) *(Medium)* — Custom comparator `a + b > b + a`.
  - [LeetCode 406 - Queue Reconstruction by Height](./LeetCode%20406%20-%20Queue%20Reconstruction%20by%20Height.md) *(Medium)* — Sort `(-h, k)` and insert at index `k`.
  - [LeetCode 1403 - Minimum Subsequence in Non-Increasing Order](./LeetCode%201403%20-%20Minimum%20Subsequence%20in%20Non-Increasing%20Order.md) *(Easy)* — Pick largest elements until `sub_sum > total / 2`.
  - [LeetCode 1005 - Maximize Sum Of Array After K Negations](./LeetCode%201005%20-%20Maximize%20Sum%20Of%20Array%20After%20K%20Negations.md) *(Easy)* — Negate most negative values first, then smallest abs if `k` odd.
  - [LeetCode 1090 - Largest Values From Labels](./LeetCode%201090%20-%20Largest%20Values%20From%20Labels.md) *(Medium)* — Sort by value desc, respect `useLimit`.
  - [LeetCode 410 - Split Array Largest Sum](./LeetCode%20410%20-%20Split%20Array%20Largest%20Sum.md) *(Hard)* — Binary search on answer + greedy partition check.

### Pattern 3: Greedy Monotonic Stack & Digit Optimization
- **Core Idea:** Maintain the lexicographically smallest/largest prefix by popping worse elements while budget (`k` or remaining counts) allows, or scan right-to-left to swap/decrement digits.
- **Problems:**
  - [LeetCode 316 - Remove Duplicate Letters](./LeetCode%20316%20-%20Remove%20Duplicate%20Letters.md) *(Medium)* — Monotonic stack + `last_idx`.
  - [LeetCode 402 - Remove K Digits](./LeetCode%20402%20-%20Remove%20K%20Digits.md) *(Medium)* — Pop larger preceding digits while `k > 0`.
  - [LeetCode 321 - Create Maximum Number](./LeetCode%20321%20-%20Create%20Maximum%20Number.md) *(Hard)* — Monotonic stack + greedy merge.
  - [LeetCode 670 - Maximum Swap](./LeetCode%20670%20-%20Maximum%20Swap.md) *(Medium)* — Swap leftmost smaller digit with rightmost largest digit.
  - [LeetCode 738 - Monotone Increasing Digits](./LeetCode%20738%20-%20Monotone%20Increasing%20Digits.md) *(Medium)* — Decrement cliff digit and set suffix to `9`s.
  - [LeetCode 921 - Minimum Add to Make Parentheses Valid](./LeetCode%20921%20-%20Minimum%20Add%20to%20Make%20Parentheses%20Valid.md) *(Medium)* — Track unmatched `open` and `needed_open`.
  - [LeetCode 678 - Valid Parenthesis String](./LeetCode%20678%20-%20Valid%20Parenthesis%20String.md) *(Medium)* — Track feasible `[low, high]` open-bracket range.

### Pattern 4: Two-Pass Slope, Prefix Reset, Counting & Heap Scheduling
- **Core Idea:** Handle left and right constraints in two passes (Candy), reset start when prefix sum dips below 0 (Gas Station), or greedily pair/schedule by frequency.
- **Problems:**
  - [LeetCode 135 - Candy](./LeetCode%20135%20-%20Candy.md) *(Hard)* — Left-to-right + right-to-left slope passes.
  - [LeetCode 134 - Gas Station](./LeetCode%20134%20-%20Gas%20Station.md) *(Medium)* — If `tank < 0`, reset `start = i + 1` (if `total >= 0`, unique solution exists).
  - [LeetCode 334 - Increasing Triplet Subsequence](./LeetCode%20334%20-%20Increasing%20Triplet%20Subsequence.md) *(Medium)* — Track `first`, `second` thresholds ($k=3$ LIS).
  - [LeetCode 122 - Best Time to Buy and Sell Stock II](./LeetCode%20122%20-%20Best%20Time%20to%20Buy%20and%20Sell%20Stock%20II.md) *(Medium)* — Collect every positive `prices[i] - prices[i-1]`.
  - [LeetCode 714 - Best Time to Buy and Sell Stock with Transaction Fee](./LeetCode%20714%20-%20Best%20Time%20to%20Buy%20and%20Sell%20Stock%20with%20Transaction%20Fee.md) *(Medium)* — Greedy effective buy price (or 2-state DP).
  - [LeetCode 621 - Task Scheduler](./LeetCode%20621%20-%20Task%20Scheduler.md) *(Medium)* — Max-frequency idle-slot math / Max-Heap.
  - [LeetCode 767 - Reorganize String](./LeetCode%20767%20-%20Reorganize%20String.md) *(Medium)* — Place most frequent char at even indices first (or Max-Heap).
  - [LeetCode 659 - Split Array into Consecutive Subsequences](./LeetCode%20659%20-%20Split%20Array%20into%20Consecutive%20Subsequences.md) *(Medium)* — Prefer extending existing chain over starting new length-3 chain.
  - [LeetCode 1338 - Reduce Array Size to The Half](./LeetCode%201338%20-%20Reduce%20Array%20Size%20to%20The%20Half.md) *(Medium)* — Pick highest frequencies first.
  - [LeetCode 409 - Longest Palindrome](./LeetCode%20409%20-%20Longest%20Palindrome.md) *(Easy)* — Sum even parts + at most 1 odd center.
  - [LeetCode 781 - Rabbits in Forest](./LeetCode%20781%20-%20Rabbits%20in%20Forest.md) *(Medium)* — Group counts `ceil(count / (x + 1)) * (x + 1)`.
  - [LeetCode 1221 - Split a String in Balanced Strings](./LeetCode%201221%20-%20Split%20a%20String%20in%20Balanced%20Strings.md) *(Easy)* — Increment ans whenever `balance == 0`.
  - [LeetCode 605 - Can Place Flowers](./LeetCode%20605%20-%20Can%20Place%20Flowers.md) *(Easy)* — Greedily plant when `left == 0 and curr == 0 and right == 0`.
  - [LeetCode 860 - Lemonade Change](./LeetCode%20860%20-%20Lemonade%20Change.md) *(Easy)* — Prefer giving `$10 + $5` over `3 × $5` for `$20`.
  - [LeetCode 807 - Max Increase to Keep City Skyline](./LeetCode%20807%20-%20Max%20Increase%20to%20Keep%20City%20Skyline.md) *(Medium)* — `min(row_max[r], col_max[c]) - grid[r][c]`.
  - [LeetCode 861 - Score After Flipping Matrix](./LeetCode%20861%20-%20Score%20After%20Flipping%20Matrix.md) *(Medium)* — Flip rows so MSB is 1, then flip cols with more 0s than 1s.
  - [LeetCode 1386 - Cinema Seat Allocation](./LeetCode%201386%20-%20Cinema%20Seat%20Allocation.md) *(Medium)* — Bitmask check for 3 contiguous 4-seat blocks per reserved row.

---

## 4. Cross-Chapter Bridges & Tradeoffs
- **Greedy vs. DP:** Always verify with a counterexample (e.g., Coin Change `[1, 3, 4]` for target `6`: greedy picks `4+1+1=3`, optimal DP picks `3+3=2`).
