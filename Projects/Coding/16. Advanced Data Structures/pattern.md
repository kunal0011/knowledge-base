# Chapter 16: Advanced Data Structures — Pattern Guide

> **Navigation:** [← Bit Manipulation](../14.%20Bit%20Manipulation/pattern.md) | [Coding Home](../README.md) | [Masterclass Index](../Coding%20-%20LeetCode%20Masterclass%20Index.md)

---

## 1. Core Intuition & When to Reach for This Chapter

When standard arrays, hash maps, and heaps hit a wall—because you need **dynamic range queries with updates**, **online order statistics** (*"count elements $< x$"* or *"merge/query intervals"*), or **sub-quadratic string indexing**—Advanced Data Structures bridge $O(N)$ per query down to $O(\log N)$ or $O(1)$.

**Reach for Advanced Data Structures when you see:**
- **Mutable range queries** (*"update index `i`, query sum/min/max on `[l, r]`"*).
- **Range updates + range queries** (*"add `v` to `[l, r]`"*, *"set `[l, r]` to `1`"*, *"falling squares / range module"*).
- **Dynamic ordered sets / interval merging** (*"find ceiling/floor in $O(\log N)$"*, *"count inversions / smaller elements to the right"*).
- **Sub-quadratic substring queries** (*"longest duplicate substring"*, *"count distinct substrings"*, *"multi-pattern search"*).
- **Static Range Minimum/Maximum Query (RMQ)** in $O(1)$ per query.

---

## 2. Pattern Ideation & Decision Flowchart

```mermaid
flowchart TD
    A["Advanced Data Structure Problem"] --> B{"Range Queries on<br/>an Array?"}
    B -- "Static array + Idempotent (min/max/gcd)" --> P5["Pattern 5: Sparse Table (O(1) RMQ)"]
    B -- "Point Update + Prefix Sum/XOR" --> P1["Pattern 1: Fenwick Tree (BIT)"]
    B -- "Arbitrary Monoid / Range Updates" --> P2["Pattern 2: Segment Tree (+ Lazy Propagation)"]
    A --> C{"Dynamic Ordered Set,<br/>Intervals, or Floor/Ceiling?"}
    C -- "Yes" --> P3["Pattern 3: Self-Balancing BST (Red-Black / AVL)"]
    A --> D{"Substring Indexing,<br/>LCP, or Distinct Substrings?"}
    D -- "Yes" --> P4["Pattern 4: Suffix Array + Kasai LCP / Suffix Tree"]
    A --> E{"Dynamic Connectivity<br/>or Weighted Components?"}
    E -- "Yes" --> P5B["Pattern 5: Disjoint Set Union (DSU)"]
```

---

## 3. Complexity & Tradeoff Matrix

| Data Structure | Build | Point Update | Range Update | Query | Space | Best For | Guide |
|:---|:---:|:---:|:---:|:---:|:---:|:---|:---|
| **Fenwick Tree (BIT)** | $O(N)$ | $O(\log N)$ | $O(\log N)^*$ | $O(\log N)$ | $O(N)$ | Prefix sums, XOR, inversion counts | [01. Fenwick Tree](./01.%20Fenwick%20Tree%20%28Binary%20Indexed%20Tree%29.md) |
| **Segment Tree** | $O(N)$ | $O(\log N)$ | $O(\log N)$ (Lazy) | $O(\log N)$ | $O(4N)$ | Any associative op (`min`, `max`, `sum`, `gcd`), range assign | [02. Segment Tree](./02.%20Segment%20Tree%20%26%20Lazy%20Propagation.md) |
| **Red-Black / AVL Tree** | $O(N \log N)$ | $O(\log N)$ | — | $O(\log N)$ | $O(N)$ | `lower_bound`, `floor/ceiling`, `TreeMap`, dynamic intervals | [03. Red-Black & AVL](./03.%20Self-Balancing%20BSTs%20%28Red-Black%20Tree%20%26%20AVL%29.md) |
| **Suffix Array + LCP** | $O(N \log N)$ | — | — | $O(P \log N)$ | $O(N)$ | Longest repeated substring, distinct substrings | [04. Suffix Array & Tree](./04.%20Suffix%20Array%2C%20LCP%20%26%20Suffix%20Tree.md) |
| **Suffix Tree (Ukkonen)** | $O(N)$ | — | — | $O(P)$ | $O(N)$ | Linear-time pattern match, LCS of $K$ strings | [04. Suffix Array & Tree](./04.%20Suffix%20Array%2C%20LCP%20%26%20Suffix%20Tree.md) |
| **Sparse Table** | $O(N \log N)$ | Static | Static | $O(1)$ | $O(N \log N)$ | Static RMQ (`min`, `max`, `gcd`), LCA via Euler Tour | [05. Sparse Table & DSU](./05.%20Sparse%20Table%20%26%20Advanced%20Union-Find%20%28DSU%29.md) |
| **Disjoint Set Union** | $O(N)$ | $O(\alpha(N))$ | — | $O(\alpha(N))$ | $O(N)$ | Dynamic connectivity, Kruskal MST, cycle detection | [05. Sparse Table & DSU](./05.%20Sparse%20Table%20%26%20Advanced%20Union-Find%20%28DSU%29.md) |

---

## 4. Sub-Patterns, Short Notes, Techniques & Chapter Guides

### Pattern 1: Fenwick Tree (Binary Indexed Tree) — Prefix & Inversion Counting
- **Core Idea:** Index `i` stores the aggregate of `i & -i` elements ending at `i`. Move up to parents with `i += i & -i` (update) and down to prefix chunks with `i -= i & -i` (query).
- **Short Notes & Techniques:**
  - **Always 1-Indexed:** `tree = [0] * (n + 1)` — index `0` loops infinitely on `i += i & -i`!
  - **Coordinate Compression + BIT (LC 315):** Map `sorted(set(nums))` to `1..U`, scan `nums` **right-to-left**, query `bit.query(rank - 1)` for strictly smaller elements to the right, then `bit.add(rank, 1)`.
- **Guide:** [01. Fenwick Tree (Binary Indexed Tree)](./01.%20Fenwick%20Tree%20%28Binary%20Indexed%20Tree%29.md)
- **Solved Problems:**
  - [LeetCode 307 - Range Sum Query - Mutable](./LeetCode%20307%20-%20Range%20Sum%20Query%20-%20Mutable.md) *(Medium)* — Point update + prefix range sum in $O(\log N)$.
  - [LeetCode 315 - Count of Smaller Numbers After Self](./LeetCode%20315%20-%20Count%20of%20Smaller%20Numbers%20After%20Self.md) *(Hard)* — Coordinate compression + right-to-left BIT sweep.

---

### Pattern 2: Segment Tree & Lazy Propagation — General Monoid Range Queries
- **Core Idea:** A binary tree over `[0, N-1]` where each node merges left and right children. **Lazy Propagation** defers range updates (`add` / `assign`) at internal nodes until a child is visited.
- **Short Notes & Techniques:**
  - **Coordinate Compression vs. Dynamic (Sparse) Segment Tree:** If all coordinates are known offline (LC 699), compress coordinates into `[0..2N]` and use a standard `4 * M` array; if coordinates arrive online up to $10^9$ (LC 715), allocate child nodes lazily!
  - **Push-Down Before Recursing:** Always call `push(node, l, r)` before descending to children on both `update` and `query` so stale lazy tags never corrupt partial overlaps.
- **Guide:** [02. Segment Tree & Lazy Propagation](./02.%20Segment%20Tree%20%26%20Lazy%20Propagation.md)
- **Solved Problems:**
  - [LeetCode 699 - Falling Squares](./LeetCode%20699%20-%20Falling%20Squares.md) *(Hard)* — Coordinate compression + lazy range-assign & max query.
  - [LeetCode 715 - Range Module](./LeetCode%20715%20-%20Range%20Module.md) *(Hard)* — Dynamic (sparse) segment tree over $[1, 10^9]$.

---

### Pattern 3: Self-Balancing BSTs (Red-Black Tree & AVL) — Dynamic Order & Intervals
- **Core Idea:** Maintain $O(\log N)$ tree height via rotations and invariants. Powers C++ `std::map`/`std::set`, Java `TreeMap`/`TreeSet`, and Python `sortedcontainers.SortedList`.
- **Short Notes & Techniques:**
  - **Interval Merging in `TreeMap` (LC 352):** Store disjoint `[start, end]` intervals keyed by `start`. On adding `val`, check `floorKey(val)` and `ceilingKey(val)` to decide whether `val` merges left, right, both, or creates a new `[val, val]` entry.
  - **Sliding Window Median (LC 480):** Either maintain two balanced multisets / `SortedList` of size $K$, or use Two Heaps with a lazy-deletion `Counter`.
- **Guide:** [03. Self-Balancing BSTs (Red-Black Tree & AVL)](./03.%20Self-Balancing%20BSTs%20%28Red-Black%20Tree%20%26%20AVL%29.md)
- **Solved Problems:**
  - [LeetCode 352 - Data Stream as Disjoint Intervals](./LeetCode%20352%20-%20Data%20Stream%20as%20Disjoint%20Intervals.md) *(Hard)* — `TreeMap` `lowerKey`/`higherKey` interval merging.
  - [LeetCode 480 - Sliding Window Median](./LeetCode%20480%20-%20Sliding%20Window%20Median.md) *(Hard)* — `std::multiset` / Two Heaps with lazy deletion.

---

### Pattern 4: Suffix Array, Kasai's LCP & Suffix Tree — Substring Indexing
- **Core Idea:** Sort all $N$ suffixes of a string into `SA[0..N-1]` using prefix doubling ($O(N \log N)$), then compute adjacent longest common prefixes `LCP[i]` in $O(N)$ via **Kasai's Algorithm**.
- **Short Notes & Techniques:**
  - **Longest Duplicate Substring (LC 1044):** Either take `max(LCP)` directly from Suffix Array + Kasai ($O(N \log N)$ deterministic), or Binary Search on length $L$ + 64-bit / double-mod Rabin-Karp rolling hash ($O(N \log N)$ expected).
  - **Distinct Substrings Formula:** $\frac{N(N+1)}{2} - \sum_{i=1}^{N-1} \text{LCP}[i]$.
- **Guide:** [04. Suffix Array, LCP & Suffix Tree](./04.%20Suffix%20Array%2C%20LCP%20%26%20Suffix%20Tree.md)
- **Solved Problems:**
  - [LeetCode 1044 - Longest Duplicate Substring](./LeetCode%201044%20-%20Longest%20Duplicate%20Substring.md) *(Hard)* — Suffix Array + LCP (and Binary Search + Rabin-Karp).

---

### Pattern 5: Sparse Table ($O(1)$ RMQ) & Advanced Union-Find (DSU)
- **Core Idea:** **Sparse Table** precomputes answers for all power-of-two lengths $2^k$ so any idempotent range query (`min`, `max`, `gcd`) answers in $O(1)$ using two overlapping intervals. **DSU** merges equivalence classes in $O(\alpha(N))$ amortized time.
- **Short Notes & Techniques:**
  - **Email-to-Account DSU (LC 721):** Map each `email -> first_account_id` in a dictionary; whenever an email is seen again, `union(curr_id, email_to_id[email])`. Finally group emails by `find(id)` and sort!
- **Guide:** [05. Sparse Table & Advanced Union-Find (DSU)](./05.%20Sparse%20Table%20%26%20Advanced%20Union-Find%20%28DSU%29.md)
- **Solved Problems:**
  - [LeetCode 721 - Accounts Merge](./LeetCode%20721%20-%20Accounts%20Merge.md) *(Medium)* — DSU with email-to-account ID mapping.

---

## 5. Cross-Chapter Bridges
- **Sliding Window + BBST / BIT:** [LC 220 Contains Duplicate III](../03.%20Sliding%20Window/LeetCode%20220%20-%20Contains%20Duplicate%20III.md) uses a `TreeSet`/ordered window (or value buckets).
- **Heap + Sweep-Line vs. Segment Tree:** [LC 218 The Skyline Problem](../09.%20Heap%20%26%20Priority%20Queue/LeetCode%20218%20-%20The%20Skyline%20Problem.md) can be solved with either a Sweep-Line Max-Heap or a Coordinate-Compressed Segment Tree.
- **Graphs + DSU:** [LC 261](../11.%20Graphs/LeetCode%20261%20-%20Graph%20Valid%20Tree.md) and [LC 684](../11.%20Graphs/LeetCode%20684%20-%20Redundant%20Connection.md) use Path-Compressed Union-Find.