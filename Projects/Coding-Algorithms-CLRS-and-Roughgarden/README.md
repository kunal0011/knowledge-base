# Algorithms — CLRS (*Introduction to Algorithms*) & Tim Roughgarden (*Algorithms Illuminated*)

A beginner-first, mathematically rigorous companion combining **Cormen, Leiserson, Rivest & Stein (CLRS, 4th Ed.)** and **Tim Roughgarden (*Algorithms Illuminated*, Parts 1–4)** — from Master Theorem & Divide-and-Conquer to Graphs, Dynamic Programming, Network Flow, and NP-Completeness.

---

## Prerequisites & Knowledge-Base Cross-Links

| Prerequisite / Companion | Where It Connects |
|---|---|
| [Coding & Problem Solving](../Coding/README.md) | Implementation patterns, LeetCode/interview applications |
| [Probability — Blitzstein & Hwang](../AI-Probability-Blitzstein-Hwang-Stat110/README.md) | Randomized Quicksort, Quickselect, Bloom filters, Karger's Min-Cut |
| [Convex Optimization — Boyd & Vandenberghe](../AI-Convex-Optimization-Boyd-Vandenberghe/README.md) | Linear programming duality, Max-Flow Min-Cut |
| [Designing Data-Intensive Applications](../Distributed-Designing-Data-Intensive-Applications/README.md) | B-trees, LSM trees, Bloom filters, consistent hashing, distributed consensus |
| [System Design — Alex Xu](../Distributed-System-Design-Alex-Xu/README.md) | Rate limiters, topological task scheduling, shortest-path routing |

---

## Module Roadmap

| # | Sub-Module | Coverage | Core Topics | Lab |
|---|---|---|---|---|
| 01 | [Asymptotics, Recurrences & Divide-and-Conquer](Ch01-Asymptotics-Recurrences-and-Divide-Conquer/01-Chapter-Notes.md) | CLRS Ch 1–4 / Roughgarden Pt 1 | $O/\Omega/\Theta$, Master Theorem, Karatsuba multiplication, MergeSort inversions | [ch01_divide_conquer.py](Ch01-Asymptotics-Recurrences-and-Divide-Conquer/ch01_divide_conquer.py) |
| 02 | [Sorting, Order Statistics & Hashing](Ch02-Sorting-Order-Statistics-and-Hashing/01-Chapter-Notes.md) | CLRS Ch 6–11 / Roughgarden Pt 1–2 | $\Omega(n \log n)$ lower bound, Quicksort, Quickselect $O(n)$, Universal Hashing, Bloom Filters | [ch02_sorting_hashing.py](Ch02-Sorting-Order-Statistics-and-Hashing/ch02_sorting_hashing.py) |
| 03 | [Dynamic Programming & Greedy](Ch03-Dynamic-Programming-and-Greedy/01-Chapter-Notes.md) | CLRS Ch 14–15 / Roughgarden Pt 3 | Optimal substructure, 0/1 Knapsack, LCS/Edit Distance, Huffman Coding, Activity Selection | [ch03_dp_greedy.py](Ch03-Dynamic-Programming-and-Greedy/ch03_dp_greedy.py) |
| 04 | [Graph Algorithms & Shortest Paths](Ch04-Graph-Algorithms-and-Shortest-Paths/01-Chapter-Notes.md) | CLRS Ch 20–23 / Roughgarden Pt 2–3 | BFS/DFS, Topological Sort, Kosaraju SCC, Dijkstra, Bellman-Ford, Kruskal/Prim MST | [ch04_graphs_mst.py](Ch04-Graph-Algorithms-and-Shortest-Paths/ch04_graphs_mst.py) |
| 05 | [Network Flow, Randomized & NP-Completeness](Ch05-Network-Flow-Randomized-and-NP-Completeness/01-Chapter-Notes.md) | CLRS Ch 24, 34 / Roughgarden Pt 4 | Max-Flow Min-Cut (Edmonds-Karp), Karger's Min-Cut, P vs NP, reductions & approximations | [ch05_flow_np.py](Ch05-Network-Flow-Randomized-and-NP-Completeness/ch05_flow_np.py) |
