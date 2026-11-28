---
date: "2026-11-27"
type: leetcode-solution
category: "Graphs"
folder: "11. Graphs"
title: "LeetCode 1091: Shortest Path in Binary Matrix"
tags:
  - leetcode
  - coding
  - graphs
  - bfs
  - matrix
  - meta
  - amazon
---

# LeetCode 1091: Shortest Path in Binary Matrix

**Target Companies:** Meta (#1 Grid BFS), Amazon, Google, Apple  
**Difficulty:** Medium  
**Topic:** 8-Directional Unweighted Shortest Path BFS

---

### Problem Statement

Given an `n x n` binary matrix `grid`, return *the length of the shortest **clear path** in the matrix*. If there is no clear path, return `-1`.

A **clear path** is a path from the top-left cell `(0, 0)` to the bottom-right cell `(n - 1, n - 1)` such that:
- All visited cells of the path are `0`.
- All adjacent cells of the path are **8-directionally** connected.

The **length of a clear path** is the number of visited cells of this path.

---

### Input & Output Formats & Constraints

- **Input:** `grid: List[List[int]]`
- **Output:** `int`
- **Constraints:**
  - $1 \le n \le 100$
  - `grid[r][c]` is `0` or `1`.

---

### Key Idea & Intuition

Because all 8-directional steps have uniform weight `1`, standard **BFS** from `(0, 0)` finds the shortest path in $O(N^2)$.
Mark cells visited **upon enqueuing** (not upon dequeuing) to prevent exponential duplicate enqueues.

---

### Solution Approach (Step-by-Step)

1. If `grid[0][0] == 1` or `grid[n - 1][n - 1] == 1`: return `-1`.
2. Initialize `q = deque([(0, 0, 1)])` and mark `grid[0][0] = 1` (visited).
3. While `q`:
   - Pop `(r, c, dist)`.
   - If `r == n - 1 and c == n - 1`: return `dist`.
   - For each of the 8 neighbors `(nr, nc)`:
     - If in bounds and `grid[nr][nc] == 0`:
       - Mark `grid[nr][nc] = 1`, enqueue `(nr, nc, dist + 1)`.
4. Return `-1`.

---

### Visual Algorithm Walkthrough

```
0 0 0
1 1 0
1 1 0

(0,0,1) -> (0,1,2) -> (0,2,3) -> (1,2,4) -> (2,2,5)
Shortest clear path length = 5 (or via (0,0)->(0,1)->(1,2)->(2,2) = 4!)
Wait: (0,1) to (1,2) is diagonal! So length = 4!
```

---

### Solved Examples with Multiple Inputs

#### Example 1
- **Input:** `grid = [[0,0,0],[1,1,0],[1,1,0]]`
- **Output:** `4`

#### Example 2
- **Input:** `grid = [[1,0,0],[1,1,0],[1,1,0]]`
- **Output:** `-1`

---

### Multi-Language Implementations

#### 1. Python 3 (Clean, Typed)
```python
from collections import deque
from typing import List

class Solution:
    def shortestPathBinaryMatrix(self, grid: List[List[int]]) -> int:
        n = len(grid)
        if grid[0][0] == 1 or grid[n - 1][n - 1] == 1:
            return -1

        q: deque[tuple[int, int, int]] = deque([(0, 0, 1)])
        grid[0][0] = 1
        dirs = [(-1,-1), (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0), (1,1)]

        while q:
            r, c, dist = q.popleft()
            if r == n - 1 and c == n - 1:
                return dist
            for dr, dc in dirs:
                nr, nc = r + dr, c + dc
                if 0 <= nr < n and 0 <= nc < n and grid[nr][nc] == 0:
                    grid[nr][nc] = 1
                    q.append((nr, nc, dist + 1))

        return -1
```

#### 2. C++ (C++17 / STL)
```cpp
#include <array>
#include <queue>
#include <tuple>
#include <vector>

class Solution {
public:
    int shortestPathBinaryMatrix(std::vector<std::vector<int>>& grid) {
        int n = grid.size();
        if (grid[0][0] == 1 || grid[n - 1][n - 1] == 1) return -1;

        std::queue<std::tuple<int, int, int>> q;
        q.emplace(0, 0, 1);
        grid[0][0] = 1;

        static constexpr int dr[] = {-1,-1,-1,0,0,1,1,1};
        static constexpr int dc[] = {-1,0,1,-1,1,-1,0,1};

        while (!q.empty()) {
            auto [r, c, dist] = q.front();
            q.pop();
            if (r == n - 1 && c == n - 1) return dist;
            for (int d = 0; d < 8; ++d) {
                int nr = r + dr[d], nc = c + dc[d];
                if (nr >= 0 && nr < n && nc >= 0 && nc < n && grid[nr][nc] == 0) {
                    grid[nr][nc] = 1;
                    q.emplace(nr, nc, dist + 1);
                }
            }
        }
        return -1;
    }
};
```

#### 3. Java (Modern, Typed)
```java
import java.util.ArrayDeque;
import java.util.Queue;

class Solution {
    public int shortestPathBinaryMatrix(int[][] grid) {
        int n = grid.length;
        if (grid[0][0] == 1 || grid[n - 1][n - 1] == 1) return -1;

        Queue<int[]> q = new ArrayDeque<>();
        q.offer(new int[] { 0, 0, 1 });
        grid[0][0] = 1;
        int[][] dirs = {{-1,-1},{-1,0},{-1,1},{0,-1},{0,1},{1,-1},{1,0},{1,1}};

        while (!q.isEmpty()) {
            int[] cur = q.poll();
            int r = cur[0], c = cur[1], dist = cur[2];
            if (r == n - 1 && c == n - 1) return dist;
            for (int[] d : dirs) {
                int nr = r + d[0], nc = c + d[1];
                if (nr >= 0 && nr < n && nc >= 0 && nc < n && grid[nr][nc] == 0) {
                    grid[nr][nc] = 1;
                    q.offer(new int[] { nr, nc, dist + 1 });
                }
            }
        }
        return -1;
    }
}
```

---

### Complexity Analysis

- **Time Complexity:** $O(N^2)$ — Each cell is enqueued at most once.
- **Space Complexity:** $O(N^2)$ — BFS queue (in-place visited marking avoids a separate `visited` matrix).

---

### Takeaway Pattern & Interview Traps

1. **Meta Follow-up:** "What if you must also reconstruct and return the actual shortest path?" Store a `parent[nr][nc] = (r, c)` map/array and backtrack from `(n - 1, n - 1)` to `(0, 0)`.
