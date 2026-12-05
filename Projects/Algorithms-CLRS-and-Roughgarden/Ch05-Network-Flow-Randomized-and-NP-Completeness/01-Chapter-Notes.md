# Chapter 5: Network Flow, Randomized Algorithms, NP-Completeness & Approximations (Deep Dive)

## 1. Beginner Intuition
What do we do when a problem cannot be solved by a standard greedy/DP/shortest-path algorithm?
- **Network Flow:** Models resource routing, bipartite matching, and image segmentation as pushing flow through a directed network, solved in polynomial time via **Max-Flow Min-Cut**.
- **NP-Completeness:** Proves that a problem has **no known polynomial-time algorithm** (unless $\text{P} = \text{NP}$), guiding us to pivot to **approximation algorithms**, **randomized algorithms**, **fixed-parameter tractability**, or **heuristics**.

## 2. Core Mathematics

### 2.1 Max-Flow Min-Cut Theorem (3-Way Equivalence)
For any flow $f$ in network $(G, s, t, c)$, the following three statements are equivalent:
1. $f$ is a **maximum flow** in $G$.
2. The residual network $G_f$ contains **no augmenting path** from $s$ to $t$.
3. $|f| = c(A, B)$ for some $s$-$t$ cut $(A, B)$ (namely, $A =$ vertices reachable from $s$ in $G_f$, $B = V \setminus A$).

**Integrality Theorem:** If all capacities are integers, Ford-Fulkerson / Edmonds-Karp produces an **integer** maximum flow — which is why **Maximum Bipartite Matching** (set all capacities to $1$) solves to an exact $0/1$ matching!

### 2.2 Karger's Randomized Min-Cut Proof
Suppose a graph $G$ has $n$ vertices and a specific min-cut $C$ of size $k$.
- Every vertex must have degree $\ge k$ (otherwise isolating that single vertex gives a cut $< k$).
- Thus $|E| = \frac{1}{2}\sum_v \deg(v) \ge \frac{nk}{2}$.
- On step $i$ (when $n - i + 1$ supernodes remain), the probability of accidentally contracting an edge in $C$ is at most $\frac{k}{|E_i|} \le \frac{k}{(n-i+1)k/2} = \frac{2}{n-i+1}$.
- Probability $C$ survives **all** $n - 2$ contractions:
  $$\prod_{i=1}^{n-2} \left(1 - \frac{2}{n - i + 1}\right) = \frac{n-2}{n}\cdot\frac{n-3}{n-1}\cdots\frac{1}{3} = \frac{2}{n(n-1)} = \frac{1}{\binom{n}{2}}.$$

### 2.3 NP-Completeness Reductions: `3-SAT <=p Independent Set <=p Vertex Cover`
1. **`3-SAT <=p k-Independent-Set`:** For each clause $(l_1 \lor l_2 \lor l_3)$ with $k$ clauses, build a triangle of $3$ vertices, and add conflict edges between any literal $x$ and its negation $\bar{x}$. A $k$-independent set must pick **exactly 1 true literal per clause** without picking both $x$ and $\bar{x}$!
2. **`Independent Set <=p Vertex Cover`:** $S \subseteq V$ is an independent set **if and only if** $V \setminus S$ is a vertex cover! So $G$ has an independent set of size $\ge k \iff G$ has a vertex cover of size $\le |V| - k$.

### 2.4 Approximation Algorithms
- **Vertex Cover (2-Approx):** Maximal matching edges $(u, v)$ share no vertices, so $\text{OPT} \ge |M|$, while outputting $2|M| \le 2\,\text{OPT}$.
- **Metric TSP (2-Approx):** Compute an MST $T$ ($\text{cost}(T) \le \text{OPT}$ because deleting 1 edge from the optimal tour gives a spanning tree!). Double every edge of $T$ to get an Eulerian tour of cost $2\,\text{cost}(T)$, then **shortcut** repeated vertices using the **triangle inequality** $\implies \text{cost} \le 2\,\text{OPT}$!

---

## 3. Step-by-Step "Trivial" Details Explained
1. **Why is $|f| = c(A, B)$ when $G_f$ has no $s$-$t$ path?**
   Let $A$ be the set of vertices reachable from $s$ in $G_f$, and $B = V \setminus A$ ($t \in B$). For every edge $(u, v)$ with $u \in A, v \in B$: (a) $f(u, v) = c(u, v)$ (otherwise $(u, v)$ would be in $G_f$ and $v$ would be in $A$!), and (b) for any backward edge $(v, u)$, $f(v, u) = 0$ (otherwise backward residual edge $(u, v)$ would be in $G_f$!). Thus net flow across $(A, B)$ equals $c(A, B)$!
2. **Why does Karger's Min-Cut boost success probability from $\frac{1}{n^2}$ to $1 - \frac{1}{n}$?**
   Using $1 - x \le e^{-x}$: repeating $T = \binom{n}{2} \ln n$ independent trials gives failure probability $\le \left(1 - \frac{1}{\binom{n}{2}}\right)^{\binom{n}{2} \ln n} \le e^{-\ln n} = \frac{1}{n}$!
3. **Why does $S$ being an Independent Set $\iff$ $V \setminus S$ being a Vertex Cover?**
   "No edge has *both* endpoints in $S$" is logically identical to "Every edge has *at least one* endpoint outside $S$ (i.e. in $V \setminus S$)"!
