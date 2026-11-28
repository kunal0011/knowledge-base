---
date: "2026-11-27"
type: leetcode-solution
category: "Graphs"
folder: "11. Graphs"
title: "LeetCode 261: Graph Valid Tree"
tags:
  - leetcode
  - coding
  - graphs
  - union-find
  - dfs
  - google
  - meta
---

# LeetCode 261: Graph Valid Tree

**Target Companies:** Google, Meta, LinkedIn, Amazon  
**Difficulty:** Medium  
**Topic:** Union-Find Cycle & Connectivity Check

---

### Problem Statement

You have a graph of `n` nodes labeled from `0` to `n - 1`. You are given an integer `n` and a list of `edges` where `edges[i] = [a_i, b_i]` indicates an undirected edge between nodes `a_i` and `b_i`.

Return `true` *if the edges of the given graph make up a valid tree, and `false` otherwise*.

---

### Input & Output Formats & Constraints

- **Input:** `n: int`, `edges: List[List[int]]`
- **Output:** `bool`
- **Constraints:**
  - $1 \le n \le 2000$
  - $0 \le \text{edges.length} \le 5000$

---

### Key Idea & Intuition

An undirected graph on $n$ nodes is a **valid tree** if and only if:
1. It has **exactly $n - 1$ edges** (`len(edges) == n - 1`).
2. It has **no cycles** (equivalently, it is **fully connected**).

Using Union-Find: if `len(edges) != n - 1`, immediately return `False`. Then process all edges; if any edge connects two nodes already in the same component (`find(u) == find(v)`), a cycle exists $\implies$ return `False`. Otherwise return `True`.

---

### Solution Approach (Step-by-Step)

1. If `len(edges) != n - 1`: return `False`.
2. Initialize `parent = list(range(n))` and `rank = [0] * n`.
3. For each `[u, v]` in `edges`:
   - If `not union(u, v)`: return `False`.
4. Return `True`.

---

### Visual Algorithm Walkthrough

```
n = 5, edges = [[0,1], [0,2], [0,3], [1,4]]
len(edges) == 4 == n - 1 (pass)
Union(0,1), Union(0,2), Union(0,3), Union(1,4) -> all distinct roots -> True!
```

---

### Solved Examples with Multiple Inputs

#### Example 1: Valid Tree
- **Input:** `n = 5, edges = [[0,1],[0,2],[0,3],[1,4]]`
- **Output:** `true`

#### Example 2: Cycle Present
- **Input:** `n = 5, edges = [[0,1],[1,2],[2,3],[1,3],[1,4]]`
- **Output:** `false` (`len(edges) = 5 != 4`)

---

### Multi-Language Implementations

#### 1. Python 3 (Clean, Typed)
```python
from typing import List

class Solution:
    def validTree(self, n: int, edges: List[List[int]]) -> bool:
        if len(edges) != n - 1:
            return False

        parent = list(range(n))
        rank = [0] * n

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for u, v in edges:
            ru, rv = find(u), find(v)
            if ru == rv:
                return False
            if rank[ru] < rank[rv]:
                ru, rv = rv, ru
            parent[rv] = ru
            if rank[ru] == rank[rv]:
                rank[ru] += 1

        return True
```

#### 2. C++ (C++17 / STL)
```cpp
#include <numeric>
#include <vector>

class Solution {
    int find(std::vector<int>& parent, int x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    }

public:
    bool validTree(int n, const std::vector<std::vector<int>>& edges) {
        if (static_cast<int>(edges.size()) != n - 1) return false;
        std::vector<int> parent(n), rank(n, 0);
        std::iota(parent.begin(), parent.end(), 0);

        for (const auto& e : edges) {
            int ru = find(parent, e[0]), rv = find(parent, e[1]);
            if (ru == rv) return false;
            if (rank[ru] < rank[rv]) std::swap(ru, rv);
            parent[rv] = ru;
            if (rank[ru] == rank[rv]) ++rank[ru];
        }
        return true;
    }
};
```

#### 3. Java (Modern, Typed)
```java
class Solution {
    public boolean validTree(int n, int[][] edges) {
        if (edges.length != n - 1) return false;
        int[] parent = new int[n];
        int[] rank = new int[n];
        for (int i = 0; i < n; i++) parent[i] = i;

        for (int[] e : edges) {
            int ru = find(parent, e[0]);
            int rv = find(parent, e[1]);
            if (ru == rv) return false;
            if (rank[ru] < rank[rv]) {
                int tmp = ru; ru = rv; rv = tmp;
            }
            parent[rv] = ru;
            if (rank[ru] == rank[rv]) rank[ru]++;
        }
        return true;
    }

    private int find(int[] parent, int x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    }
}
```

---

### Complexity Analysis

- **Time Complexity:** $O(N \cdot \alpha(N))$ — Nearly $O(N)$ with path compression and union by rank.
- **Space Complexity:** $O(N)$.

---

### Takeaway Pattern & Interview Traps

1. **Graph Theory Identity:** Any two of `{connected, acyclic, |E| == |V| - 1}` automatically imply the third! Checking `len(edges) == n - 1` upfront guarantees that acyclicity implies full connectivity.
