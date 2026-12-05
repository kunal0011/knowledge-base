# Chapter 4: Graph Algorithms, Shortest Paths & MSTs (Deep Dive)

## 1. Beginner Intuition
Graph algorithms fall into three foundational families:
1. **Traversals & Structure ($O(V+E)$):** BFS (layers / unweighted shortest paths), DFS (discovery/finish timestamps, cycle detection, Topological Sort, Kosaraju's Strongly Connected Components).
2. **Shortest Paths:** Dijkstra (non-negative weights), Bellman-Ford (negative weights + negative cycle detection), Floyd-Warshall (all-pairs $O(V^3)$).
3. **Minimum Spanning Trees:** Kruskal (Union-Find) and Prim (greedy min-heap), both justified by the **Cut Property**.

## 2. Core Mathematics

### 2.1 DFS Edge Classification & Cycle Detection
During DFS, color vertices `WHITE` (unvisited), `GRAY` (on recursion stack), `BLACK` (finished):
- Exploring edge $(u, v)$ where $v$ is **`GRAY`** discovers a **Back Edge** $\iff$ $G$ contains a **directed cycle**!
- **Topological Sort:** In a DAG, ordering vertices in **decreasing order of DFS finish time $f[u]$** guarantees every edge $(u, v)$ has $f[u] > f[v]$.
- **Kosaraju's SCC Algorithm ($O(V+E)$):**
  1. Run DFS on $G$ to record finish times $f[u]$.
  2. Reverse all edges to form $G^T$.
  3. Run DFS on $G^T$ in **decreasing order of $f[u]$** — each DFS tree in Pass 2 is an exact Strongly Connected Component!

### 2.2 Dijkstra Correctness Proof (Induction on Finalized Set $S$)
**Invariant:** For every $u \in S$, $d[u] = \delta(s, u)$.
**Inductive Step:** Suppose $u \notin S$ minimizes $d[u]$ and is popped next. If $d[u] > \delta(s, u)$, let $P$ be a true shortest $s \to u$ path, and let $(x, y)$ be the first edge on $P$ leaving $S$ ($x \in S, y \notin S$). Because $w \ge 0$:
$$d[y] \le d[x] + w(x, y) = \delta(s, x) + w(x, y) = \delta(s, y) \le \delta(s, u) < d[u],$$
contradicting that $u$ minimized $d[\cdot]$ outside $S$! Notice where $w \ge 0$ was used: $\delta(s, y) \le \delta(s, u)$ fails if later edges on $P$ can be negative!

### 2.3 Bellman-Ford & Floyd-Warshall
- **Bellman-Ford ($O(VE)$):** Relax all $E$ edges $V-1$ times. Run 1 extra pass: any further decrease proves a negative cycle reachable from $s$.
- **Floyd-Warshall ($O(V^3)$):** Allow intermediate vertices from $\{1, \dots, k\}$:
  $$d_{ij}^{(k)} = \min\big(d_{ij}^{(k-1)},\; d_{ik}^{(k-1)} + d_{kj}^{(k-1)}\big).$$

### 2.4 MST Cut Property & Union-Find Complexity
- **Cut Property:** For any cut $(S, V \setminus S)$, let $e = (u, v)$ be the unique minimum-weight edge crossing $(S, V \setminus S)$. Then $e$ belongs to **every** MST of $G$.
- **Union-Find:** With **union by rank** and **path compression**, $m$ operations on $n$ elements run in $O(m \alpha(n))$ time, where $\alpha(n) \le 4$ for all practical universe sizes ($n \le 10^{80}$).

---

## 3. Step-by-Step "Trivial" Details Explained
1. **Why does Kosaraju's Pass 2 process vertices in *decreasing* order of $f[u]$ on $G^T$?**
   In the condensation DAG of SCCs, a source SCC (no incoming edges) can have edges *out* to sink SCCs, so a vertex in a source SCC finishes **last** (highest $f[u]$). Reversing all edges in $G^T$ turns that source SCC into a **sink SCC** (no outgoing edges in $G^T$!). Starting Pass 2 at the highest $f[u]$ traps the DFS inside that single SCC without leaking into others!
2. **Why does Bellman-Ford need exactly $V - 1$ iterations?**
   A simple shortest path in a graph with $V$ vertices has at most $V - 1$ edges. Each full pass over all edges extends the guaranteed shortest-path length by at least $1$ edge!
3. **Why is Prim's algorithm $O((V+E)\log V)$ almost identical to Dijkstra?**
   Both maintain a priority queue of frontier vertices! Dijkstra keys each vertex by $d[v] = \text{dist}(s, u) + w(u, v)$ (total distance from source), whereas Prim keys each vertex by $\text{key}[v] = w(u, v)$ (cheapest single edge connecting $v$ to the growing tree).
