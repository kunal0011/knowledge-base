# LeetCode Masterclass & Coding Interview Patterns

[![Problems](https://img.shields.io/badge/LeetCode%20Problems-391%20Solutions-blue.svg)](#pattern-overview)
[![Difficulty](https://img.shields.io/badge/Difficulty-51%20Easy%20%7C%20260%20Medium%20%7C%2080%20Hard-orange.svg)](#pattern-overview)
[![Patterns](https://img.shields.io/badge/Algorithmic%20Patterns-14%20Categories-success.svg)](#pattern-overview)
![Languages](https://img.shields.io/badge/Languages-Python%203%20%7C%20C%2B%2B%20%7C%20Java-brightgreen.svg)
![Target Level](https://img.shields.io/badge/Target%20Level-FAANG%20%7C%20Amazon%20%7C%20Google-purple.svg)

> A comprehensive, interview-tested knowledge base of **391 LeetCode solutions** (**51 Easy · 260 Medium · 80 Hard**) covering all 14 fundamental algorithmic paradigms. Each problem includes a complete problem breakdown, target company tags, core algorithmic insights, multi-language implementations (**Python 3, C++, Java**), visual algorithm walkthroughs (including tree diagrams, DP tables, and graph matrices), worked-out execution traces, complexity bounds, and interview traps.

---

## 🧭 Repository Structure

```
Projects/Coding/
├── Coding - LeetCode Masterclass Index.md    # Master curriculum navigation hub
├── 01. Arrays & Hashing                # 19 problems
├── 02. Two Pointers                    # 18 problems
├── 03. Sliding Window                  # 39 problems
├── 04. Stack                           # 24 problems
├── 05. Queue                           # 13 problems
├── 06. Binary Search                   # 17 problems
├── 07. Linked List                     # 15 problems
├── 08. Trees                           # 26 problems
├── 09. Heap & Priority Queue           # 22 problems
├── 10. Backtracking                    # 37 problems
├── 11. Graphs                          # 25 problems
├── 12. Dynamic Programming             # 72 problems
├── 13. Greedy                          # 48 problems
├── 14. Bit Manipulation                # 16 problems
├── 15. Languages                       # 45 technical guides & textbooks (Python, Java, C++)
└── 16. Advanced Data Structures        # Segment Tree, Fenwick Tree, Red-Black/AVL, Suffix Array/Tree, Sparse Table & DSU
```

---

## 📊 Pattern Overview

| # | Algorithmic Pattern | Problems | Core Paradigms & Focus | Navigation | Pattern Guide |
|:---:|:---|:---:|:---|:---:|:---:|
| **01** | **Arrays & Hashing** | `19` | Hash maps, frequency counters, prefix sums, matrix transformations, and sorting tricks. | [Browse](01.%20Arrays%20%26%20Hashing/) | [pattern.md](01.%20Arrays%20%26%20Hashing/pattern.md) |
| **02** | **Two Pointers** | `18` | Inward-converging pointers, fast/slow runners, sorted array transformations, and partition strategies. | [Browse](02.%20Two%20Pointers/) | [pattern.md](02.%20Two%20Pointers/pattern.md) |
| **03** | **Sliding Window** | `39` | Fixed and dynamic size windows, monotonic deques, substring frequencies, and constraint optimization. | [Browse](03.%20Sliding%20Window/) | [pattern.md](03.%20Sliding%20Window/pattern.md) |
| **04** | **Stack** | `24` | Monotonic stacks, expression evaluators, parenthesis matching, and next greater element patterns. | [Browse](04.%20Stack/) | [pattern.md](04.%20Stack/pattern.md) |
| **05** | **Queue** | `13` | FIFO scheduling, circular queues, rate limiting hit counters, and shortest subarray monotonic queues. | [Browse](05.%20Queue/) | [pattern.md](05.%20Queue/pattern.md) |
| **06** | **Binary Search** | `17` | Search space reduction, monotonic predicate functions, rotated arrays, and boundary detection. | [Browse](06.%20Binary%20Search/) | [pattern.md](06.%20Binary%20Search/pattern.md) |
| **07** | **Linked List** | `15` | In-place reversal, Floyd cycle detection, fast & slow pointers, dummy heads, and LRU/LFU caches. | [Browse](07.%20Linked%20List/) | [pattern.md](07.%20Linked%20List/pattern.md) |
| **08** | **Trees** | `26` | DFS/BFS traversals, lowest common ancestor, path sum validation, BSTs, and Trie prefix trees. | [Browse](08.%20Trees/) | [pattern.md](08.%20Trees/pattern.md) |
| **09** | **Heap & Priority Queue** | `22` | Top-K elements, streaming medians, interval scheduling, and greedy priority queues. | [Browse](09.%20Heap%20%26%20Priority%20Queue/) | [pattern.md](09.%20Heap%20%26%20Priority%20Queue/pattern.md) |
| **10** | **Backtracking** | `37` | State space tree search, permutations, combinations, subset generation, pruning, and constraint satisfaction. | [Browse](10.%20Backtracking/) | [pattern.md](10.%20Backtracking/pattern.md) |
| **11** | **Graphs** | `25` | BFS shortest paths, DFS connectivity, topological sort, Dijkstra, union-find, and bipartite graphs. | [Browse](11.%20Graphs/) | [pattern.md](11.%20Graphs/pattern.md) |
| **12** | **Dynamic Programming** | `72` | 1D/2D memoization, knapsack variants, longest common subsequences, interval DP, and state compression. | [Browse](12.%20Dynamic%20Programming/) | [pattern.md](12.%20Dynamic%20Programming/pattern.md) |
| **13** | **Greedy** | `48` | Locally optimal choice paradigms, interval scheduling, jump games, and exchange arguments. | [Browse](13.%20Greedy/) | [pattern.md](13.%20Greedy/pattern.md) |
| **14** | **Bit Manipulation** | `16` | Bitwise XOR/AND/OR tricks, bitmasks, 2's complement properties, and subset bitmasking. | [Browse](14.%20Bit%20Manipulation/) | [pattern.md](14.%20Bit%20Manipulation/pattern.md) |
| **15** | **Languages** | `45 Guides` | Deep-dive runtime internals, memory models, canonical textbooks (Stroustrup, Fluent Python, Effective Java). | [Browse](15.%20Languages/) | — |
| **16** | **Advanced Data Structures** | `5 Guides + 8 Problems` | Fenwick Tree (BIT), Segment Tree & Lazy Propagation, Red-Black/AVL Trees, Suffix Array/Tree, Sparse Table & Advanced DSU. | [Browse](16.%20Advanced%20Data%20Structures/) | [pattern.md](16.%20Advanced%20Data%20Structures/pattern.md) |

---

## 🎯 Pattern Recognition Cheat Sheet (How to Pick the Right Pattern)

| Problem Signal / Constraint | Primary Pattern(s) | Classic Anchor Problems |
|:---|:---|:---|
| Input size $N \le 20$ ("all subsets / permutations / ways") | **Backtracking** or **Bitmask DP** | LC 46, LC 78, LC 51, LC 465 |
| Sorted array or monotonic predicate ("find min/max feasible X") | **Binary Search** / **Two Pointers** | LC 33, LC 167, LC 875, LC 1011 |
| Contiguous subarray / substring with constraint ("longest / shortest") | **Sliding Window** (positive) or **Prefix Sum + HashMap / Monotonic Deque** (negatives) | LC 3, LC 76, LC 560, LC 862 |
| "Next greater / smaller element", nested brackets, expression parsing | **Monotonic Stack** / **Stack** | LC 20, LC 84, LC 224, LC 739 |
| "Top K", "Kth largest", streaming median, merge K sorted | **Heap / Priority Queue** | LC 23, LC 215, LC 295, LC 347 |
| Shortest path in unweighted graph / grid | **BFS** (`Queue`) | LC 127, LC 994, LC 1091 |
| Shortest path with positive weights / dependencies / connectivity | **Dijkstra** / **Topo Sort** / **Union-Find** | LC 207, LC 261, LC 743 |
| Overlapping subproblems, "count total ways", "min/max cost" | **Dynamic Programming** | LC 70, LC 198, LC 322, LC 1143 |
| Overlapping intervals, scheduling, local optimal choice | **Greedy** + Sorting | LC 56, LC 57, LC 253, LC 435 |
| Single non-duplicate number, XOR pairs, power-of-2 checks | **Bit Manipulation** | LC 136, LC 191, LC 260, LC 338 |

---

## 🗺️ High-Yield 4-Week Interview Study Roadmap

- **Week 1 — Core Foundations:** `01. Arrays & Hashing` (LC 1, 49, 128, 238, 271, 560) $\to$ `02. Two Pointers` (LC 15, 75, 88, 125, 167) $\to$ `03. Sliding Window` (LC 3, 76, 424, 904)
- **Week 2 — Linear Structures & Search:** `04. Stack` (LC 20, 84, 155, 227, 739) $\to$ `05. Queue` (LC 239, 346, 362, 862) $\to$ `06. Binary Search` (LC 4, 33, 153, 528, 875) $\to$ `07. Linked List` (LC 21, 141, 142, 146, 206)
- **Week 3 — Trees, Heaps & Graphs:** `08. Trees` (LC 98, 102, 104, 105, 124, 208, 226, 230, 236, 297) $\to$ `09. Heap` (LC 23, 215, 295, 621, 692, 973) $\to$ `11. Graphs` (LC 127, 130, 200, 207, 261, 417, 1091)
- **Week 4 — Recursion, Optimization & Polish:** `10. Backtracking` (LC 39, 46, 51, 78, 79) $\to$ `12. Dynamic Programming` (LC 5, 53, 70, 72, 139, 198, 300, 309, 322, 416, 1143) $\to$ `13. Greedy` (LC 45, 55, 56, 57, 134, 435) $\to$ `14. Bit Manipulation` (LC 7, 136, 190, 191, 268, 338)

---

## 📚 Comprehensive Problem Catalog

For the complete indexed list of all **391 problems** with difficulty levels, target companies, and direct links, see the [Coding - LeetCode Masterclass Index](Coding%20-%20LeetCode%20Masterclass%20Index.md).

---

## 🔀 Multi-Paradigm Problems (Compare Approaches)

Several classic interview problems appear in multiple topic folders because interviewers frequently ask for **alternative space/time tradeoffs**:

| Problem | Primary Approaches Covered Across Folders |
|:---|:---|
| **LC 42: Trapping Rain Water** | [04. Stack](04.%20Stack/LeetCode%2042%20-%20Trapping%20Rain%20Water.md) (Monotonic Stack) vs. [12. Dynamic Programming](12.%20Dynamic%20Programming/LeetCode%2042%20-%20Trapping%20Rain%20Water.md) (Prefix/Suffix Max DP) |
| **LC 239: Sliding Window Maximum** | [03. Sliding Window](03.%20Sliding%20Window/LeetCode%20239%20-%20Sliding%20Window%20Maximum.md) / [05. Queue](05.%20Queue/LeetCode%20239%20-%20Sliding%20Window%20Maximum.md) (Monotonic Deque $O(N)$) vs. [09. Heap](09.%20Heap%20%26%20Priority%20Queue/LeetCode%20239%20-%20Sliding%20Window%20Maximum.md) (Lazy Max-Heap $O(N \log N)$) |
| **LC 347: Top K Frequent Elements** | [01. Arrays & Hashing](01.%20Arrays%20%26%20Hashing/LeetCode%20347%20-%20Top%20K%20Frequent%20Elements.md) (Bucket Sort $O(N)$) vs. [09. Heap](09.%20Heap%20%26%20Priority%20Queue/LeetCode%20347%20-%20Top%20K%20Frequent%20Elements.md) (Min-Heap $O(N \log K)$) |
| **LC 410: Split Array Largest Sum** | [06. Binary Search](06.%20Binary%20Search/LeetCode%20410%20-%20Split%20Array%20Largest%20Sum.md) (Binary Search on Answer) vs. [12. Dynamic Programming](12.%20Dynamic%20Programming/LeetCode%20410%20-%20Split%20Array%20Largest%20Sum.md) (2D Partition DP) |
| **LC 435: Non-overlapping Intervals** | [13. Greedy](13.%20Greedy/LeetCode%20435%20-%20Non-overlapping%20Intervals.md) (Earliest End Time) vs. [12. Dynamic Programming](12.%20Dynamic%20Programming/LeetCode%20435%20-%20Non-overlapping%20Intervals.md) (LIS-Style DP) |
| **LC 862: Shortest Subarray with Sum $\ge$ K** | [05. Queue](05.%20Queue/LeetCode%20862%20-%20Shortest%20Subarray%20with%20Sum%20at%20Least%20K.md) (Monotonic Deque $O(N)$) vs. [09. Heap](09.%20Heap%20%26%20Priority%20Queue/LeetCode%20862%20-%20Shortest%20Subarray%20with%20Sum%20at%20Least%20K.md) (Min-Heap $O(N \log N)$) |
