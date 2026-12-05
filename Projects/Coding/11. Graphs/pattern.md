# Chapter 11: Graphs — Pattern Guide

> **Navigation:** [← Backtracking](../10.%20Backtracking/pattern.md) | [Coding Home](../README.md) | [Masterclass Index](../Coding%20-%20LeetCode%20Masterclass%20Index.md) | [Next: Dynamic Programming →](../12.%20Dynamic%20Programming/pattern.md)

---

## 1. Core Intuition & Complexity Cheat Sheet

Graphs model arbitrary **pairwise relationships** (`(u, v)` edges or 4/8-directional grid neighbors). Choosing the right graph algorithm depends on three questions: **Is it weighted? Is it directed? Do we need shortest paths, connectivity, or ordering?**

| Algorithm | Graph Type & Weights | Time | Space |
| :--- | :--- | :--- | :--- |
| BFS / Multi-Source BFS | Unweighted | $O(V + E)$ | $O(V)$ |
| 0-1 BFS (`deque`) | Weights $\in \{0, 1\}$ | $O(V + E)$ | $O(V)$ |
| Dijkstra (Min-Heap) | Non-negative weights ($\ge 0$) | $O(E \log V)$ | $O(V + E)$ |
| Bellman-Ford ($K$ stops) | Negative weights / $\le K$ hops | $O(K \cdot E)$ | $O(V)$ |
| Floyd-Warshall | All-pairs ($V \le 400$) | $O(V^3)$ | $O(V^2)$ |
| Kahn's Topo Sort | Directed Acyclic Graph (DAG) | $O(V + E)$ | $O(V + E)$ |
| Union-Find (DSU) | Undirected connectivity / MST | $O(E \cdot \alpha(V))$ | $O(V)$ |

---

## 2. Pattern Ideation & Decision Flowchart

```mermaid
flowchart TD
    A["Graph Problem"] --> B{"Shortest path?"}
    B -- "Unweighted / Multi-source / State-space" --> P1["Pattern 1: BFS / Multi-Source BFS / 0-1 BFS"]
    B -- "Positive weights" --> P2["Pattern 2: Dijkstra / Bellman-Ford / Floyd-Warshall"]
    A --> C{"Dependencies / DAG /<br/>Eulerian path?"}
    C -- "Yes" --> P3["Pattern 3: Topological Sort (Kahn's), DAG DP & Hierholzer"]
    A --> D{"Connectivity, Cycle, MST,<br/>or Bridges?"}
    D -- "Undirected components / MST / Bridges" --> P4["Pattern 4: Union-Find (DSU), Prim's MST & Tarjan"]
    D -- "Flood fill / Clone / 2-Coloring" --> P5["Pattern 5: DFS Flood Fill & Bipartite Coloring"]
```

---

## 3. Sub-Patterns, Short Notes, Techniques & Chapter Problems

### Pattern 1: Unweighted BFS, Multi-Source BFS, State-Space & 0-1 BFS
- **Core Idea:** Standard BFS finds shortest paths in unweighted graphs.
- **Short Notes & Techniques by Variety:**
  - **Multi-Source BFS (LC 994, LC 317):** Enqueue *all* sources at `dist = 0` before starting the loop! Avoids $O(S \cdot (V+E))$ separate BFS runs.
  - **State-Space BFS (LC 864):** When revisiting a node is allowed if you hold a new key/status, include the bitmask in `visited`: `(r, c, key_mask)`.
  - **0-1 BFS (LC 2290):** When edge weights are `0` or `1`, use a `deque`: push `0`-weight transitions to the **front** (`appendleft`) and `1`-weight transitions to the **back** (`append`). Runs in $O(V + E)$ vs Dijkstra's $O(E \log V)$!
  - **Bipartite Hypergraph BFS (LC 815 Bus Routes):** Map `stop -> [routes]` instead of `stop -> [stops]` to avoid $O(S^2)$ clique blowup; mark **routes** visited!
- **Common Pitfalls:** Marking `visited` on **pop** instead of on **enqueue** in standard BFS (causes duplicate enqueues and TLE on dense grids!).
- **Problems:**
  - [LeetCode 127 - Word Ladder](./LeetCode%20127%20-%20Word%20Ladder.md) *(Hard)* — Implicit transformation graph BFS.
  - [LeetCode 1091 - Shortest Path in Binary Matrix](./LeetCode%201091%20-%20Shortest%20Path%20in%20Binary%20Matrix.md) *(Medium)* — 8-directional unweighted grid BFS.
  - [LeetCode 994 - Rotting Oranges](./LeetCode%20994%20-%20Rotting%20Oranges.md) *(Medium)* — Multi-source level-order BFS.
  - [LeetCode 317 - Shortest Distance from All Buildings](./LeetCode%20317%20-%20Shortest%20Distance%20from%20All%20Buildings.md) *(Hard)* — Multi-source BFS from buildings with reachability count.
  - [LeetCode 815 - Bus Routes](./LeetCode%20815%20-%20Bus%20Routes.md) *(Hard)* — Route-level BFS over bipartite stop-route graph.
  - [LeetCode 864 - Shortest Path to Get All Keys](./LeetCode%20864%20-%20Shortest%20Path%20to%20Get%20All%20Keys.md) *(Hard)* — State-space BFS `(r, c, key_mask)`.
  - [LeetCode 2290 - Minimum Obstacle Removal to Reach Corner](./LeetCode%202290%20-%20Minimum%20Obstacle%20Removal%20to%20Reach%20Corner.md) *(Hard)* — 0-1 BFS with deque.

---

### Pattern 2: Weighted Shortest Paths (Dijkstra, Bellman-Ford, Floyd-Warshall)
- **Core Idea:** Match the relaxation algorithm to weight signs and hop constraints.
- **Short Notes & Techniques by Variety:**
  - **Dijkstra (LC 743):** Pop `(d, u)`; immediately `if d > dist[u]: continue` (lazy stale-entry skip).
  - **At Most $K$ Stops (LC 787):** Run $K + 1$ rounds of Bellman-Ford using a **snapshot `tmp = dist[:]`** each round so paths don't chain more than $1$ edge per round! *(Note: in hop-constrained Dijkstra, `visited` must track `(node, stops)` or `min_stops[node]`, NOT just `dist[node]`!)*
  - **Floyd-Warshall (LC 1334):** Loop order **MUST** be `k` (intermediate) outer, `i` middle, `j` inner: `dist[i][j] = min(dist[i][j], dist[i][k] + dist[k][j])`.
- **Problems:**
  - [LeetCode 743 - Network Delay Time](./LeetCode%20743%20-%20Network%20Delay%20Time.md) *(Medium)* — Classic Dijkstra's algorithm.
  - [LeetCode 787 - Cheapest Flights Within K Stops](./LeetCode%20787%20-%20Cheapest%20Flights%20Within%20K%20Stops.md) *(Medium)* — $K+1$ iterations of Bellman-Ford (or hop-state Dijkstra).
  - [LeetCode 1334 - Find the City With the Smallest Number of Neighbors at a Threshold Distance](./LeetCode%201334%20-%20Find%20the%20City%20With%20the%20Smallest%20Number%20of%20Neighbors%20at%20a%20Threshold%20Distance.md) *(Medium)* — Floyd-Warshall all-pairs shortest paths.

---

### Pattern 3: Topological Sort (Kahn's Algorithm), DAG DP & Eulerian Paths
- **Core Idea:** For directed dependency graphs (DAGs), **Kahn's Algorithm** repeatedly pops `indegree == 0` nodes; if `len(order) < N`, a cycle exists.
- **Short Notes & Techniques by Variety:**
  - **Alien Dictionary (LC 269):** Compare adjacent words `w1, w2` at the *first* differing character (`w1[j] != w2[j]`) to add edge `w1[j] -> w2[j]`, then **break**! Watch the invalid prefix edge case: `len(w1) > len(w2) and w1.startswith(w2)` $\implies$ return `""` immediately! Deduplicate edges before computing `indegree`.
  - **Hierholzer's Eulerian Path (LC 332):** Sort neighbors (or use min-heap per node) and pop edges greedily (`while adj[u]: dfs(adj[u].pop())`), appending `u` **post-order** and reversing at the end!
- **Template (Kahn's):**
  ```python
  q = deque([u for u in range(n) if indeg[u] == 0])
  order = []
  while q:
      u = q.popleft()
      order.append(u)
      for v in adj[u]:
          indeg[v] -= 1
          if indeg[v] == 0:
              q.append(v)
  ```
- **Problems:**
  - [LeetCode 207 - Course Schedule](./LeetCode%20207%20-%20Course%20Schedule.md) *(Medium)* — Directed cycle detection via Kahn's / 3-color DFS.
  - [LeetCode 210 - Course Schedule II](./LeetCode%20210%20-%20Course%20Schedule%20II.md) *(Medium)* — Return topological order.
  - [LeetCode 269 - Alien Dictionary](./LeetCode%20269%20-%20Alien%20Dictionary.md) *(Hard)* — Extract edge constraints from adjacent words + topological sort.
  - [LeetCode 329 - Longest Increasing Path in a Matrix](./LeetCode%20329%20-%20Longest%20Increasing%20Path%20in%20a%20Matrix.md) *(Hard)* — Implicit DAG + memoized DFS.
  - [LeetCode 332 - Reconstruct Itinerary](./LeetCode%20332%20-%20Reconstruct%20Itinerary.md) *(Hard)* — Hierholzer's Eulerian path with min-heap / sorted adjacency.

---

### Pattern 4: Union-Find (DSU), Minimum Spanning Tree & Tarjan's Bridges
- **Core Idea:** **DSU** with path compression + union by rank merges components in $O(\alpha(N))$ amortized time and detects undirected cycles (`find(u) == find(v)`).
- **Short Notes & Techniques by Variety:**
  - **Graph Valid Tree (LC 261):** An undirected graph is a tree iff `len(edges) == n - 1` **and** DSU finds no cycle (or 1 connected component).
  - **Tarjan's Bridges (LC 1192):** Track `disc[u]` (discovery time) and `low[u]` (earliest ancestor reachable via back-edges). Skip `v == parent`. On tree edge `(u, v)`, `low[u] = min(low[u], low[v])`; if `low[v] > disc[u]`, `(u, v)` is a **bridge**! On back-edge, `low[u] = min(low[u], disc[v])`.
- **Problems:**
  - [LeetCode 261 - Graph Valid Tree](./LeetCode%20261%20-%20Graph%20Valid%20Tree.md) *(Medium)* — DSU: `edges == n - 1` and no cycles.
  - [LeetCode 684 - Redundant Connection](./LeetCode%20684%20-%20Redundant%20Connection.md) *(Medium)* — First edge where `find(u) == find(v)`.
  - [LeetCode 1584 - Min Cost to Connect All Points](./LeetCode%201584%20-%20Min%20Cost%20to%20Connect%20All%20Points.md) *(Medium)* — Prim's MST on dense Manhattan graph.
  - [LeetCode 1192 - Critical Connections in a Network](./LeetCode%201192%20-%20Critical%20Connections%20in%20a%20Network.md) *(Hard)* — Tarjan's DFS discovery & low-link bridge finding.

---

### Pattern 5: Flood Fill, Multi-Source Reverse DFS, Clone & Bipartite 2-Coloring
- **Core Idea:** Traverse connected components, reverse boundary-reachability edges, or 2-color for bipartiteness.
- **Short Notes & Techniques by Variety:**
  - **Boundary-Inward Reverse Flow (LC 130, LC 417):** Instead of running DFS from every interior cell, start from the **border** cells (`Pacific` top/left, `Atlantic` bottom/right) and flow **uphill** (`height[nr][nc] >= height[r][c]`). Take the intersection!
  - **Bipartite Check (LC 785):** Graph may be **disconnected** — loop `for u in range(n):` and start BFS/DFS from every uncolored node (`color[u] == -1`).
- **Problems:**
  - [LeetCode 200 - Number of Islands](./LeetCode%20200%20-%20Number%20of%20Islands.md) *(Medium)* — Connected component flood fill.
  - [LeetCode 130 - Surrounded Regions](./LeetCode%20130%20-%20Surrounded%20Regions.md) *(Medium)* — Boundary-inward flood fill to mark safe `'O'`s.
  - [LeetCode 417 - Pacific Atlantic Water Flow](./LeetCode%20417%20-%20Pacific%20Atlantic%20Water%20Flow.md) *(Medium)* — Reverse multi-source DFS/BFS from both ocean borders; take intersection.
  - [LeetCode 133 - Clone Graph](./LeetCode%20133%20-%20Clone%20Graph.md) *(Medium)* — `old_to_new` hash map during DFS/BFS.
  - [LeetCode 399 - Evaluate Division](./LeetCode%20399%20-%20Evaluate%20Division.md) *(Medium)* — Weighted directed graph path product DFS.
  - [LeetCode 785 - Is Graph Bipartite](./LeetCode%20785%20-%20Is%20Graph%20Bipartite.md) *(Medium)* — BFS/DFS 2-coloring conflict check.

---

## 4. Quick-Reference Variety Matrix

| If You See... | Use This Technique | Key Detail |
| :--- | :--- | :--- |
| Shortest path in grid w/ `0/1` costs | 0-1 BFS (`deque`) | `appendleft` for `0`, `append` for `1` |
| Shortest path w/ $\le K$ stops | Bellman-Ford ($K+1$ rounds) | Relax on `prev_dist` snapshot |
| Course prerequisites / ordering | Kahn's Topo Sort | Cycle exists iff `len(order) < n` |
| Reachable from borders/oceans | Reverse Multi-Source DFS/BFS | Start from borders, intersect sets |

---

## 5. Cross-Chapter Bridges & Tradeoffs
- **Graph BFS vs. Bitmask State:** LC 864 uses `(r, c, mask)` BFS; see [14. Bit Manipulation](../14.%20Bit%20Manipulation/LeetCode%20847%20-%20Shortest%20Path%20Visiting%20All%20Nodes.md) for the general graph version (LC 847).