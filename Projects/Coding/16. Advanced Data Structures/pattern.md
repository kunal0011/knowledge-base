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

## 4. Sub-Patterns & Chapter Guides

### Pattern 1: Fenwick Tree (Binary Indexed Tree) — Prefix & Inversion Counting
- **Core Idea:** Index `i` stores the aggregate of `i & -i` elements ending at `i`. Move up to parents with `i += i & -i` (update) and down to prefix chunks with `i -= i & -i` (query).
- **Associated Patterns:** Mutable prefix sums, **Coordinate Compression + BIT** for offline inversion counting (*Count of Smaller Numbers After Self*, *Reverse Pairs*).
- **Guide:** [01. Fenwick Tree (Binary Indexed Tree)](./01.%20Fenwick%20Tree%20%28Binary%20Indexed%20Tree%29.md)
- **Solved Problems:**
  - [LeetCode 307 - Range Sum Query - Mutable](./LeetCode%20307%20-%20Range%20Sum%20Query%20-%20Mutable.md) *(Medium)* — Point update + prefix range sum in $O(\log N)$.
  - [LeetCode 315 - Count of Smaller Numbers After Self](./LeetCode%20315%20-%20Count%20of%20Smaller%20Numbers%20After%20Self.md) *(Hard)* — Coordinate compression + right-to-left BIT sweep.

### Pattern 2: Segment Tree & Lazy Propagation — General Monoid Range Queries
- **Core Idea:** A binary tree over `[0, N-1]` where each node merges left and right children. **Lazy Propagation** defers range updates (`add` / `assign`) at internal nodes until a child is visited. **Dynamic Segment Trees** allocate nodes on demand for huge coordinate ranges ($10^9$).
- **Associated Patterns:** Range Min/Max/Sum, Lazy Range Assignment (*Falling Squares*, *Range Module*), Coordinate-Compressed Sweep-Line (*The Skyline Problem*).
- **Guide:** [02. Segment Tree & Lazy Propagation](./02.%20Segment%20Tree%20%26%20Lazy%20Propagation.md)
- **Solved Problems:**
  - [LeetCode 699 - Falling Squares](./LeetCode%20699%20-%20Falling%20Squares.md) *(Hard)* — Coordinate compression + lazy range-assign & max query.
  - [LeetCode 715 - Range Module](./LeetCode%20715%20-%20Range%20Module.md) *(Hard)* — Dynamic (sparse) segment tree over $[1, 10^9]$.

### Pattern 3: Self-Balancing BSTs (Red-Black Tree & AVL) — Dynamic Order & Intervals
- **Core Idea:** Maintain $O(\log N)$ tree height via rotations and invariants (AVL balance factor $\in \{-1, 0, 1\}$, or Red-Black 5-color rules). Powers C++ `std::map`/`std::set` and Java `TreeMap`/`TreeSet`.
- **Associated Patterns:** Sliding-window `floor`/`ceiling` queries ([LC 220](../03.%20Sliding%20Window/LeetCode%20220%20-%20Contains%20Duplicate%20III.md)), dynamic interval merging (*Data Stream as Disjoint Intervals*, *My Calendar*), and Order-Statistic queries.
- **Guide:** [03. Self-Balancing BSTs (Red-Black Tree & AVL)](./03.%20Self-Balancing%20BSTs%20%28Red-Black%20Tree%20%26%20AVL%29.md)
- **Solved Problems:**
  - [LeetCode 352 - Data Stream as Disjoint Intervals](./LeetCode%20352%20-%20Data%20Stream%20as%20Disjoint%20Intervals.md) *(Hard)* — `TreeMap` `lowerKey`/`higherKey` interval merging.
  - [LeetCode 480 - Sliding Window Median](./LeetCode%20480%20-%20Sliding%20Window%20Median.md) *(Hard)* — `std::multiset` / Two Heaps with lazy deletion.

### Pattern 4: Suffix Array, Kasai's LCP & Suffix Tree — Substring Indexing
- **Core Idea:** Sort all $N$ suffixes of a string into `SA[0..N-1]` using prefix doubling ($O(N \log N)$), then compute adjacent longest common prefixes `LCP[i]` in $O(N)$ via **Kasai's Algorithm**. Every substring is a prefix of some suffix!
- **Associated Patterns:** Longest Duplicate Substring (`max(LCP)`), Distinct Substrings Count ($\frac{N(N+1)}{2} - \sum \text{LCP}[i]$), $O(P \log N)$ binary search pattern matching, Suffix Automaton / Ukkonen's Suffix Tree.
- **Guide:** [04. Suffix Array, LCP & Suffix Tree](./04.%20Suffix%20Array%2C%20LCP%20%26%20Suffix%20Tree.md)
- **Solved Problems:**
  - [LeetCode 1044 - Longest Duplicate Substring](./LeetCode%201044%20-%20Longest%20Duplicate%20Substring.md) *(Hard)* — Suffix Array + LCP (and Binary Search + Rabin-Karp).

### Pattern 5: Sparse Table ($O(1)$ RMQ) & Advanced Union-Find (DSU)
- **Core Idea:** **Sparse Table** precomputes answers for all power-of-two lengths $2^k$ so any idempotent range query (`min`, `max`, `gcd`) answers in $O(1)$ using two overlapping intervals. **Advanced DSU** adds weighted/potential tracking and rollback for offline dynamic graphs.
- **Associated Patterns:** Static RMQ, $O(1)$ LCA via Euler Tour, Weighted DSU ([LC 399](../11.%20Graphs/LeetCode%20399%20-%20Evaluate%20Division.md)), Cycle & Connectivity ([LC 261](../11.%20Graphs/LeetCode%20261%20-%20Graph%20Valid%20Tree.md), [LC 684](../11.%20Graphs/LeetCode%20684%20-%20Redundant%20Connection.md)).
- **Guide:** [05. Sparse Table & Advanced Union-Find (DSU)](./05.%20Sparse%20Table%20%26%20Advanced%20Union-Find%20%28DSU%29.md)
- **Solved Problems:**
  - [LeetCode 721 - Accounts Merge](./LeetCode%20721%20-%20Accounts%20Merge.md) *(Medium)* — DSU with email-to-account ID mapping.

---

## 5. Cross-Chapter Bridges
- **Sliding Window + BBST / BIT:** [LC 220 Contains Duplicate III](../03.%20Sliding%20Window/LeetCode%20220%20-%20Contains%20Duplicate%20III.md) uses a `TreeSet`/ordered window (or value buckets).
- **Heap + Sweep-Line vs. Segment Tree:** [LC 218 The Skyline Problem](../09.%20Heap%20%26%20Priority%20Queue/LeetCode%20218%20-%20The%20Skyline%20Problem.md) can be solved with either a Sweep-Line Max-Heap or a Coordinate-Compressed Segment Tree.
- **Graphs + DSU:** [LC 261](../11.%20Graphs/LeetCode%20261%20-%20Graph%20Valid%20Tree.md) and [LC 684](../11.%20Graphs/LeetCode%20684%20-%20Redundant%20Connection.md) use Path-Compressed Union-Find.
