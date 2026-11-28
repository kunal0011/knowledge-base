---
date: "2026-11-27"
type: leetcode-solution
category: "Graphs"
folder: "11. Graphs"
title: "LeetCode 130: Surrounded Regions"
tags:
  - leetcode
  - coding
  - graphs
  - dfs
  - bfs
  - matrix
  - google
  - amazon
---

# LeetCode 130: Surrounded Regions

**Target Companies:** Google, Amazon, Meta, Microsoft  
**Difficulty:** Medium  
**Topic:** Boundary-Inward Flood Fill (DFS/BFS)

---

### Problem Statement

You are given an `m x n` matrix `board` containing letters `'X'` and `'O'`, **capture regions** that are **surrounded**:
- A region is **surrounded** by `'X'` cells if none of the region cells are on the border of the `board`.
- Capture a surrounded region by replacing all `'O'`s with `'X'`s **in-place**.

---

### Input & Output Formats & Constraints

- **Input:** `board: List[List[str]]`
- **Output:** `None` (modified in-place)
- **Constraints:**
  - $1 \le m, n \le 200$
  - `board[i][j]` is `'X'` or `'O'`.

---

### Key Idea & Intuition

Instead of checking every interior `'O'` region to see if it touches a border, **reverse the perspective**:
1. Any `'O'` connected to the **4 borders** can **never** be surrounded.
2. Run DFS/BFS from every border `'O'` and temporarily mark all reachable `'O'`s as `'#'` (safe).
3. In a final pass, flip every remaining `'O'` $\to$ `'X'` (captured) and every `'#'` $\to$ `'O'` (restored).

---

### Solution Approach (Step-by-Step)

1. Run `dfs(r, c)` on all `'O'` cells in row `0`, row `m - 1`, col `0`, col `n - 1`, marking them `'#'`.
2. Scan the entire grid:
   - `'O'` $\to$ `'X'`
   - `'#'` $\to$ `'O'`

---

### Visual Algorithm Walkthrough

```
X X X X       X X X X       X X X X
X O O X  -->  X O O X  -->  X X X X
X X O X       X X O X       X X X X
X O X X       X # X X       X O X X
```

---

### Solved Examples with Multiple Inputs

#### Example 1
- **Input:** `[["X","X","X","X"],["X","O","O","X"],["X","X","O","X"],["X","O","X","X"]]`
- **Output:** `[["X","X","X","X"],["X","X","X","X"],["X","X","X","X"],["X","O","X","X"]]`

---

### Multi-Language Implementations

#### 1. Python 3 (Clean, Typed)
```python
from typing import List

class Solution:
    def solve(self, board: List[List[str]]) -> None:
        m, n = len(board), len(board[0])

        def dfs(r: int, c: int) -> None:
            if r < 0 or r >= m or c < 0 or c >= n or board[r][c] != "O":
                return
            board[r][c] = "#"
            dfs(r + 1, c)
            dfs(r - 1, c)
            dfs(r, c + 1)
            dfs(r, c - 1)

        for r in range(m):
            dfs(r, 0)
            dfs(r, n - 1)
        for c in range(n):
            dfs(0, c)
            dfs(m - 1, c)

        for r in range(m):
            for c in range(n):
                if board[r][c] == "O":
                    board[r][c] = "X"
                elif board[r][c] == "#":
                    board[r][c] = "O"
```

#### 2. C++ (C++17 / STL)
```cpp
#include <vector>

class Solution {
    void dfs(std::vector<std::vector<char>>& board, int r, int c, int m, int n) {
        if (r < 0 || r >= m || c < 0 || c >= n || board[r][c] != 'O') return;
        board[r][c] = '#';
        dfs(board, r + 1, c, m, n);
        dfs(board, r - 1, c, m, n);
        dfs(board, r, c + 1, m, n);
        dfs(board, r, c - 1, m, n);
    }

public:
    void solve(std::vector<std::vector<char>>& board) {
        int m = board.size(), n = board[0].size();
        for (int r = 0; r < m; ++r) {
            dfs(board, r, 0, m, n);
            dfs(board, r, n - 1, m, n);
        }
        for (int c = 0; c < n; ++c) {
            dfs(board, 0, c, m, n);
            dfs(board, m - 1, c, m, n);
        }
        for (int r = 0; r < m; ++r) {
            for (int c = 0; c < n; ++c) {
                if (board[r][c] == 'O') board[r][c] = 'X';
                else if (board[r][c] == '#') board[r][c] = 'O';
            }
        }
    }
};
```

#### 3. Java (Modern, Typed)
```java
class Solution {
    public void solve(char[][] board) {
        int m = board.length, n = board[0].length;
        for (int r = 0; r < m; r++) {
            dfs(board, r, 0, m, n);
            dfs(board, r, n - 1, m, n);
        }
        for (int c = 0; c < n; c++) {
            dfs(board, 0, c, m, n);
            dfs(board, m - 1, c, m, n);
        }
        for (int r = 0; r < m; r++) {
            for (int c = 0; c < n; c++) {
                if (board[r][c] == 'O') board[r][c] = 'X';
                else if (board[r][c] == '#') board[r][c] = 'O';
            }
        }
    }

    private void dfs(char[][] board, int r, int c, int m, int n) {
        if (r < 0 || r >= m || c < 0 || c >= n || board[r][c] != 'O') return;
        board[r][c] = '#';
        dfs(board, r + 1, c, m, n);
        dfs(board, r - 1, c, m, n);
        dfs(board, r, c + 1, m, n);
        dfs(board, r, c - 1, m, n);
    }
}
```

---

### Complexity Analysis

- **Time Complexity:** $O(M \cdot N)$ — Each cell is visited at most a constant number of times.
- **Space Complexity:** $O(M \cdot N)$ worst-case DFS recursion depth (use iterative BFS for $O(\min(M, N))$ queue space if stack overflow is a concern).

---

### Takeaway Pattern & Interview Traps

1. **Boundary-First Thinking:** Same pattern as `LC 417 (Pacific Atlantic Water Flow)` and `LC 1020 (Number of Enclaves)`.
