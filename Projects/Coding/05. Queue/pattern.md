# Chapter 05: Queue — Pattern Guide

> **Navigation:** [← Stack](../04.%20Stack/pattern.md) | [Coding Home](../README.md) | [Masterclass Index](../Coding%20-%20LeetCode%20Masterclass%20Index.md) | [Next: Binary Search →](../06.%20Binary%20Search/pattern.md)

---

## 1. Core Intuition & Complexity Cheat Sheet

A Queue is a **FIFO (First-In, First-Out)** structure for chronological streams, round-robin scheduling, and **sliding-window monotonicity** (via a double-ended queue / `deque` that evicts stale elements from the front and dominated elements from the back).

**Reach for a Queue / Deque when you see:**
- **Time-windowed streams** (*"hits in last 300s"*, *"moving average"*) or **circular buffers**.
- **Sliding window min/max** or **DP optimization over a sliding range** `[i - k, i - 1]`.
- **Shortest subarray with sum $\ge K$ when negative numbers exist** (Prefix Sum + Monotonic Increasing Deque).
- **Round-robin / Josephus elimination**.

| Variety | Key Operation | Time | Space |
| :--- | :--- | :--- | :--- |
| Monotonic Deque | Pop expired front + dominated back | $O(N)$ amortized | $O(K)$ or $O(N)$ |
| Time-Windowed FIFO | Evict `< t - W` from front | $O(1)$ amortized | $O(W)$ |
| Circular Ring Buffer | `(head + count) % cap` | $O(1)$ worst-case | $O(\text{cap})$ |
| Queue via Two Stacks | Lazy transfer `in -> out` | $O(1)$ amortized | $O(N)$ |

---

## 2. Pattern Ideation & Decision Flowchart

```mermaid
flowchart TD
    A["Queue / Deque Problem"] --> B{"Need min/max over<br/>a sliding window?"}
    B -- "Yes (Standard / Dual / DP)" --> P1["Pattern 1: Monotonic Deque"]
    B -- "No" --> C{"Fixed capacity or<br/>time-based eviction?"}
    C -- "Time stream / Circular buffer" --> P2["Pattern 2: FIFO Stream & Circular Ring Buffer"]
    C -- "Round-robin / Queue-via-Stacks" --> P3["Pattern 3: Simulation & Structural Design"]
```

---

## 3. Sub-Patterns, Short Notes, Techniques & Chapter Problems

### Pattern 1: Monotonic Deque (Sliding Window & DP Optimization)
- **Core Idea:** Store **indices** in a `deque` in monotonic order of their values (or prefix sums). Evict expired indices from the **front** (`dq[0] <= i - k`) and dominated indices from the **back** before appending `i`.
- **Short Notes & Techniques by Variety:**
  - **Window Max/Min (LC 239, 1438):** Decreasing deque gives window max at `dq[0]`; increasing deque gives window min at `dq[0]`. For *Absolute Diff $\le$ Limit* (LC 1438), maintain **both** deques; whenever `nums[max_dq[0]] - nums[min_dq[0]] > limit`, advance `l += 1` and pop `l - 1` if it sits at the front of either deque.
  - **Prefix Sum + Monotonic Increasing Deque (LC 862):** Handles negative numbers where sliding window fails! For `P[i]`, pop front while `P[i] - P[dq[0]] >= k` (record `min(ans, i - dq[0])` — once popped, it can never give a shorter subarray later), then pop back while `P[dq[-1]] >= P[i]`.
  - **Algebraic Separation for $|x_i - x_j|$ (LC 1499):** Since $x_i \le x_j$, rewrite $y_i + y_j + x_j - x_i = (y_j + x_j) + (y_i - x_i)$. Maintain a decreasing deque of `(y_i - x_i, x_i)` and evict `x_j - x_i > k` from the front!
  - **Sliding-Window DP Optimization (LC 1696):** `dp[i] = nums[i] + max(dp[i-k..i-1])` drops from $O(NK)$ to $O(N)$ by reading `dp[dq[0]]` in $O(1)$.
- **Common Pitfalls:** Storing values instead of **indices** in the deque (you lose window-expiration tracking); in LC 862, forgetting `P = [0] + ...` for prefix starting at index `0`.
- **Template (Monotonic Decreasing Deque for Window Max):**
  ```python
  from collections import deque
  dq = deque()
  ans = []
  for i, x in enumerate(nums):
      while dq and dq[0] <= i - k:
          dq.popleft()
      while dq and nums[dq[-1]] <= x:
          dq.pop()
      dq.append(i)
      if i >= k - 1:
          ans.append(nums[dq[0]])
  ```
- **Problems:**
  - [LeetCode 239 - Sliding Window Maximum](./LeetCode%20239%20-%20Sliding%20Window%20Maximum.md) *(Hard)* — Canonical monotonic decreasing deque.
  - [LeetCode 1438 - Longest Continuous Subarray With Absolute Diff Less Than or Equal to Limit](./LeetCode%201438%20-%20Longest%20Continuous%20Subarray%20With%20Absolute%20Diff%20Less%20Than%20or%20Equal%20to%20Limit.md) *(Medium)* — Dual deques (max-deque & min-deque) with sliding `l`.
  - [LeetCode 862 - Shortest Subarray with Sum at Least K](./LeetCode%20862%20-%20Shortest%20Subarray%20with%20Sum%20at%20Least%20K.md) *(Hard)* — Prefix sums + monotonic increasing deque (handles negatives).
  - [LeetCode 918 - Maximum Sum Circular Subarray](./LeetCode%20918%20-%20Maximum%20Sum%20Circular%20Subarray.md) *(Medium)* — Kadane's dual (`max(normal_max, total - normal_min)`) or monotonic deque over $2N$ prefix sums.
  - [LeetCode 1499 - Max Value of Equation](./LeetCode%201499%20-%20Max%20Value%20of%20Equation.md) *(Hard)* — Rewrite $y_i + y_j + |x_i - x_j|$ as $(y_j + x_j) + \max(y_i - x_i)$ with $x_j - x_i \le k$.
  - [LeetCode 1696 - Jump Game VI](./LeetCode%201696%20-%20Jump%20Game%20VI.md) *(Medium)* — $O(N)$ DP optimization using monotonic decreasing deque over `[i-k, i-1]`.

---

### Pattern 2: Time-Windowed FIFO & Circular Ring Buffers
- **Core Idea:** Evict elements older than `t - window` from the front, or use a fixed-size array with `(head + count) % capacity` modulo arithmetic to avoid shifting.
- **Short Notes & Techniques by Variety:**
  - **Sliding Timestamp Queue (LC 933, 346):** Append new item, `while q[0] < t - 3000: q.popleft()`, return `len(q)`. For *Moving Average*, keep `running_sum` and subtract `q.popleft()` when `len(q) > size`.
  - **300-Slot Fixed Ring Buffer (LC 362):** When timestamps can arrive in bursts at the same second, a `times[300]` and `hits[300]` array avoids unbounded memory: at `idx = timestamp % 300`, if `times[idx] != timestamp`, reset `times[idx] = timestamp; hits[idx] = 1`; else `hits[idx] += 1`. Sum `hits[i]` where `timestamp - times[i] < 300`.
  - **Circular Queue (LC 622):** Track `head` and `count` (instead of `head` and `tail` with a dummy slot): `tail = (head + count - 1) % cap`, `isEmpty = (count == 0)`, `isFull = (count == cap)`. Much cleaner!
- **Common Pitfalls:** Confusing `< t - 3000` vs `<= t - 3000` (inclusive `[t - 3000, t]` keeps `t - 3000`!); empty-queue check before accessing `Front()` / `Rear()`.
- **Problems:**
  - [LeetCode 933 - Number of Recent Calls](./LeetCode%20933%20-%20Number%20of%20Recent%20Calls.md) *(Easy)* — Evict timestamps `< t - 3000`.
  - [LeetCode 346 - Moving Average from Data Stream](./LeetCode%20346%20-%20Moving%20Average%20from%20Data%20Stream.md) *(Easy / Medium)* — Fixed-size queue maintaining running sum.
  - [LeetCode 362 - Design Hit Counter](./LeetCode%20362%20-%20Design%20Hit%20Counter.md) *(Medium)* — 300-slot circular ring buffer `(times[idx], hits[idx])`.
  - [LeetCode 622 - Design Circular Queue](./LeetCode%20622%20-%20Design%20Circular%20Queue.md) *(Medium)* — Array ring buffer with `(head + size) % k`.

---

### Pattern 3: Round-Robin Simulation & Queue Design
- **Core Idea:** Rotate active participants by popping from front and re-enqueuing at back (with `+ n` for round offset), or achieve amortized $O(1)$ FIFO using an `in_stack` and `out_stack`.
- **Short Notes & Techniques by Variety:**
  - **Two-Stack Queue (LC 232):** Push to `in_stack`. On `pop()` / `peek()`, **only** pour `in_stack` into `out_stack` when `out_stack` is empty! Each element moves at most twice $\implies O(1)$ amortized.
  - **Dota2 Senate (LC 649):** Keep two queues `R` and `D` of senator indices. Pop `r, d`: the smaller index bans the larger and re-enqueues `winner + n` (wrapping to next round).
  - **Josephus Recurrence (LC 1823):** Simulation takes $O(NK)$; the 0-indexed mathematical recurrence `ans = (ans + k) % i` for `i` from `2` to `n` solves it in **$O(N)$ time, $O(1)$ space** (`return ans + 1`).
- **Problems:**
  - [LeetCode 232 - Implement Queue using Stacks](./LeetCode%20232%20-%20Implement%20Queue%20using%20Stacks.md) *(Easy)* — Lazy transfer from `in_stack` to `out_stack` for amortized $O(1)$.
  - [LeetCode 649 - Dota2 Senate](./LeetCode%20649%20-%20Dota2%20Senate.md) *(Medium)* — Two-queue round-robin ban simulation (`winner_idx + n`).
  - [LeetCode 1823 - Find the Winner of the Circular Game](./LeetCode%201823%20-%20Find%20the%20Winner%20of%20the%20Circular%20Game.md) *(Medium)* — Josephus queue simulation vs. $O(N)$ recurrence `f(n, k) = (f(n-1, k) + k) % n`.

---

## 4. Quick-Reference Variety Matrix

| If You See... | Use This Technique | Complexity |
| :--- | :--- | :--- |
| Max/Min in every $K$-window | Monotonic Deque (indices) | $O(N)$ / $O(K)$ |
| Shortest subarray sum $\ge K$ w/ negatives | Prefix Sum + Monotonic Increasing Deque | $O(N)$ / $O(N)$ |
| Hits in last $W$ seconds (high QPS) | Fixed $W$-slot Ring Buffer `(t % W)` | $O(1)$ / $O(W)$ |
| Queue using 2 stacks | Lazy `in_stack -> out_stack` transfer | $O(1)$ amortized |

---

## 5. Cross-Chapter Bridges & Tradeoffs
- **Monotonic Deque vs. Heap:** On LC 239 and LC 862, a Monotonic Deque achieves **$O(N)$** time, beating a lazy-deletion [09. Heap](../09.%20Heap%20%26%20Priority%20Queue/pattern.md) ($O(N \log N)$).
- **Queue vs. Graphs BFS:** Unweighted shortest-path BFS in [11. Graphs](../11.%20Graphs/pattern.md) and level-order traversal in [08. Trees](../08.%20Trees/pattern.md) are direct applications of FIFO queues.