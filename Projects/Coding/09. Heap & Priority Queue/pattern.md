# Chapter 09: Heap & Priority Queue — Pattern Guide

> **Navigation:** [← Trees](../08.%20Trees/pattern.md) | [Coding Home](../README.md) | [Masterclass Index](../Coding%20-%20LeetCode%20Masterclass%20Index.md) | [Next: Backtracking →](../10.%20Backtracking/pattern.md)

---

## 1. Core Intuition & Complexity Cheat Sheet

A Heap (Priority Queue) maintains **dynamic access to the minimum or maximum element** in $O(\log N)$ per push/pop and $O(1)$ peek. Whenever an algorithm repeatedly asks *"what is the best/smallest/largest available item right now?"* as items arrive or get consumed, a Heap replaces $O(N \log N)$ re-sorting with $O(\log N)$ updates.

*(Python Note: `heapq` is a **Min-Heap** only. Simulate a Max-Heap by negating numeric keys `(-val, item)`.)*

| Variety | Heap Type & Size | Time | Space |
| :--- | :--- | :--- | :--- |
| Top-$K$ Largest | **Min-Heap** of size $K$ | $O(N \log K)$ | $O(K)$ |
| Dynamic Median | Max-Heap `small` + Min-Heap `large` | $O(\log N)$ insert, $O(1)$ median | $O(N)$ |
| $K$-Way Merge | Min-Heap of $K$ frontier items | $O(N \log K)$ | $O(K)$ |
| Greedy Regret / Scheduling | Max/Min-Heap + optional cooldown queue | $O(N \log N)$ | $O(N)$ |

---

## 2. Pattern Ideation & Decision Flowchart

```mermaid
flowchart TD
    A["Heap / Priority Queue Problem"] --> B{"Top-K / Kth largest<br/>in array or stream?"}
    B -- "Yes" --> P1["Pattern 1: Fixed-Size K-Heap"]
    A --> C{"Streaming median or<br/>sliding window min+max?"}
    C -- "Yes" --> P2["Pattern 2: Two Heaps (Min + Max)"]
    A --> D{"Merging K sorted lists,<br/>matrix, or pairs?"}
    D -- "Yes" --> P3["Pattern 3: K-Way Merge Frontier"]
    A --> E{"Greedy scheduling, IPO,<br/>or string reorganization?"}
    E -- "Yes" --> P4["Pattern 4: Greedy Priority Scheduling"]
    A --> F{"Weighted shortest path<br/>or lazy window?"}
    F -- "Yes" --> P5["Pattern 5: Dijkstra & Lazy-Deletion Heap"]
```

---

## 3. Sub-Patterns, Short Notes, Techniques & Chapter Problems

### Pattern 1: Top-$K$ / $K$-th Largest (Fixed Size-$K$ Heap)
- **Core Idea:** To find the **$K$ largest** elements, maintain a **Min-Heap of size $K$** (the root is the $K$-th largest; anything smaller is evicted!). Symmetrically, use a **Max-Heap of size $K$** for the $K$ smallest.
- **Short Notes & Techniques by Variety:**
  - **Why Min-Heap for $K$ Largest:** Keeping the $K$ largest means evicting the *smallest* whenever size exceeds $K$ — a Min-Heap gives $O(1)$ access to that smallest element!
  - **Custom Reverse String Tie-Breaker (LC 692):** Negating strings isn't possible in Python `heapq`. Either use a small wrapper class `__lt__` for size-$K$ min-heap, or push `(-freq, word)` into an $O(N)$ heapify and pop $K$ times ($O(N + K \log N)$).
  - **Bottom-Up `heapify`:** `heapq.heapify(arr)` builds a heap in **$O(N)$** time (faster than $N$ pushes which take $O(N \log N)$).
- **Template:**
  ```python
  import heapq
  min_heap = []
  for x in nums:
      heapq.heappush(min_heap, x)
      if len(min_heap) > k:
          heapq.heappop(min_heap)
  return min_heap[0]
  ```
- **Problems:**
  - [LeetCode 215 - Kth Largest Element in an Array](./LeetCode%20215%20-%20Kth%20Largest%20Element%20in%20an%20Array.md) *(Medium)* — Size-$K$ min-heap (or Quickselect $O(N)$ avg).
  - [LeetCode 703 - Kth Largest Element in a Stream](./LeetCode%20703%20-%20Kth%20Largest%20Element%20in%20a%20Stream.md) *(Easy)* — Streaming size-$K$ min-heap.
  - [LeetCode 973 - K Closest Points to Origin](./LeetCode%20973%20-%20K%20Closest%20Points%20to%20Origin.md) *(Medium)* — Size-$K$ max-heap on squared distance.
  - [LeetCode 347 - Top K Frequent Elements](./LeetCode%20347%20-%20Top%20K%20Frequent%20Elements.md) *(Medium)* — Frequency map + size-$K$ min-heap (or Bucket Sort).
  - [LeetCode 692 - Top K Frequent Words](./LeetCode%20692%20-%20Top%20K%20Frequent%20Words.md) *(Medium)* — Custom tie-breaking comparator (`-freq, word`).
  - [LeetCode 451 - Sort Characters By Frequency](./LeetCode%20451%20-%20Sort%20Characters%20By%20Frequency.md) *(Medium)* — Max-heap by char count (or Bucket Sort).
  - [LeetCode 506 - Relative Ranks](./LeetCode%20506%20-%20Relative%20Ranks.md) *(Easy)* — Max-heap with original index tracking.
  - [LeetCode 912 - Sort an Array](./LeetCode%20912%20-%20Sort%20an%20Array.md) *(Medium)* — In-place $O(1)$ space Heap Sort.

---

### Pattern 2: Two Heaps (Dynamic Median & Dual Extremes)
- **Core Idea:** Split the stream into a **lower half** (Max-Heap `small`) and **upper half** (Min-Heap `large`), keeping `0 <= len(small) - len(large) <= 1`. The median is always at the heap tops!
- **Short Notes & Techniques:**
  - **2-Step Push Protocol (Avoids Ordering Bugs!):** Always push new `num` into `small`, pop `small`'s max and push it into `large` (guarantees `max(small) <= min(large)`), then if `len(large) > len(small)`, pop `large`'s min back to `small`.
  - **Lazy Deletion for Sliding Window (LC 1438 / LC 480):** Track `invalid` counts in a map; only pop from a heap top when `top` is marked invalid (while maintaining a *valid* size balance).
- **Problems:**
  - [LeetCode 295 - Find Median from Data Stream](./LeetCode%20295%20-%20Find%20Median%20from%20Data%20Stream.md) *(Hard)* — Balanced Max-Heap + Min-Heap.
  - [LeetCode 1438 - Longest Continuous Subarray With Absolute Diff ≤ Limit](./LeetCode%201438%20-%20Longest%20Continuous%20Subarray%20With%20Absolute%20Diff%20%E2%89%A4%20Limit.md) *(Medium)* — Two heaps with lazy index eviction (or Dual Monotonic Deques).

---

### Pattern 3: $K$-Way Merge Frontier
- **Core Idea:** Push the head of each sorted list/row into a Min-Heap. Pop the global minimum and push its successor (`next` node or `(r, c + 1)`).
- **Short Notes & Techniques:**
  - **Avoiding Duplicate Pairs in LC 373:** Either seed the heap with `(nums1[i] + nums2[0], i, 0)` for `i in range(min(k, len(nums1)))` and only advance `(i, j + 1)` (eliminates the need for a `visited` set!), or push both `(i+1, j)` and `(i, j+1)` with a `visited` set.
  - **Tiebreaker in Python:** Always include a unique index `i` in `(node.val, i, node)` when pushing non-comparable objects like `ListNode`.
- **Problems:**
  - [LeetCode 23 - Merge k Sorted Lists](./LeetCode%2023%20-%20Merge%20k%20Sorted%20Lists.md) *(Hard)* — Min-heap of $K$ list heads.
  - [LeetCode 373 - Find K Pairs with Smallest Sums](./LeetCode%20373%20-%20Find%20K%20Pairs%20with%20Smallest%20Sums.md) *(Medium)* — Frontier expansion `(i, j+1)` / `(i+1, 0)` with visited set.
  - [LeetCode 378 - Kth Smallest Element in a Sorted Matrix](./LeetCode%20378%20-%20Kth%20Smallest%20Element%20in%20a%20Sorted%20Matrix.md) *(Medium)* — Min-heap row-frontier (or binary search on value).
  - [LeetCode 355 - Design Twitter](./LeetCode%20355%20-%20Design%20Twitter.md) *(Medium)* — $K$-way merge of followed users' recent tweet timelines.

---

### Pattern 4: Greedy Priority Scheduling & Resource Allocation
- **Core Idea:** Always process the highest-frequency task, most-profitable affordable project, or swap a past worst choice when a resource runs out (**regret greedy**).
- **Short Notes & Techniques by Variety:**
  - **Cooldown Queue + Max-Heap (LC 621, LC 767):** Pop most frequent task, decrement count, and park `(count, ready_time)` in a FIFO cooldown queue until `time == ready_time`. For *Reorganize String*, simply hold the single `prev = (count + 1, char)` item for one step!
  - **Two-Stage Capital/Profit Unlock (LC 502 IPO):** Sort projects by `capital` ascending; at each of $K$ rounds, push all newly affordable `(-profit)` into a Max-Heap and pop the best.
  - **Regret Greedy (LC 1642):** Use ladders first (push climbs into a Min-Heap); once `len(ladders_used) > ladders`, pop the **smallest** ladder climb and pay for it with `bricks`!
  - **Skyline Sweep-Line (LC 218):** Sort `(x, -h)` for building starts (tallest first!) and `(x, h)` for ends (shortest first). Maintain a lazy-deletion Max-Heap (or `Counter`) of active heights and emit a keypoint whenever `curr_max != prev_max`.
- **Problems:**
  - [LeetCode 621 - Task Scheduler](./LeetCode%20621%20-%20Task%20Scheduler.md) *(Medium)* — Max-heap + cooldown queue (or $O(1)$ math formula).
  - [LeetCode 767 - Reorganize String](./LeetCode%20767%20-%20Reorganize%20String.md) *(Medium)* — Max-heap greedy character interleaving with `prev` hold.
  - [LeetCode 502 - IPO](./LeetCode%20502%20-%20IPO.md) *(Hard)* — Sort by capital + Max-heap of profits for unlocked projects.
  - [LeetCode 1642 - Furthest Building You Can Reach](./LeetCode%201642%20-%20Furthest%20Building%20You%20Can%20Reach.md) *(Medium)* — Min-heap of ladder climbs; replace smallest ladder climb with bricks.
  - [LeetCode 218 - The Skyline Problem](./LeetCode%20218%20-%20The%20Skyline%20Problem.md) *(Hard)* — Sweep-line events + lazy-deletion Max-Heap of active building heights.

---

### Pattern 5: Shortest Path (Dijkstra) & Lazy-Deletion Sliding Window
- **Core Idea:** Use a Min-Heap `(dist, node)` to always relax the closest unsettled node, or lazily discard out-of-window heap tops (`top_idx < l`).
- **Short Notes & Techniques:**
  - In Dijkstra, **skip stale heap entries** (`if d > dist[u]: continue`) right after popping! Never try to decrease-key inside Python's `heapq` — pushing a fresher `(new_d, u)` and lazily skipping stale pops is cleaner and just as fast ($O(E \log V)$).
- **Problems:**
  - [LeetCode 743 - Network Delay Time](./LeetCode%20743%20-%20Network%20Delay%20Time.md) *(Medium)* — Classic Dijkstra's algorithm.
  - [LeetCode 239 - Sliding Window Maximum](./LeetCode%20239%20-%20Sliding%20Window%20Maximum.md) *(Hard)* — Max-heap with lazy out-of-window deletion.
  - [LeetCode 862 - Shortest Subarray with Sum at Least K](./LeetCode%20862%20-%20Shortest%20Subarray%20with%20Sum%20at%20Least%20K.md) *(Hard)* — Min-heap of prefix sums (vs. $O(N)$ Monotonic Deque).

---

## 4. Quick-Reference Variety Matrix

| If You See... | Use This Technique | Key Detail |
| :--- | :--- | :--- |
| Top-$K$ largest in stream | Size-$K$ Min-Heap | Root is $K$-th largest |
| Streaming median | Max-Heap `small` + Min-Heap `large` | Always push to `small`, rebalance to `large` |
| Merge $K$ sorted rows/lists | Min-Heap of frontier `(val, row, col)` | Seed with col `0` of each row |
| Regret greedy (ladders/bricks) | Min-Heap of past choices | Evict smallest choice when budget exceeded |

---

## 5. Cross-Chapter Bridges & Tradeoffs
- **Heap vs. Monotonic Deque:** On sliding-window problems (LC 239, LC 862, LC 1438), a Heap takes $O(N \log N)$ while a Monotonic Deque in [05. Queue](../05.%20Queue/pattern.md) takes $O(N)$.
- **Heap vs. Quickselect / Bucket Sort:** On static Top-$K$ problems (LC 215, LC 347), Quickselect / Bucket Sort achieve $O(N)$ average/worst time, while a Heap generalizes to **streams** (LC 703, LC 295).