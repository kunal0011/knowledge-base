---
date: "2026-11-27"
type: leetcode-solution
category: "Backtracking"
folder: "10. Backtracking"
title: "LeetCode 52: N-Queens II"
tags:
  - leetcode
  - coding
  - backtracking
  - bit-manipulation
  - amazon
  - google
---

# LeetCode 52: N-Queens II

**Target Companies:** Amazon, Google, Microsoft, Meta  
**Difficulty:** Hard  
**Topic:** Bitmask-Accelerated Backtracking

---

### Problem Statement

The **n-queens** puzzle is the problem of placing `n` queens on an `n x n` chessboard such that no two queens attack each other.

Given an integer `n`, return *the number of distinct solutions to the **n-queens** puzzle*.

---

### Input & Output Formats & Constraints

- **Input:** `n: int`
- **Output:** `int`
- **Constraints:**
  - $1 \le n \le 9$

---

### Key Idea & Intuition

Since we only need the **count** (not board strings), we can track occupied columns, main diagonals (`row - col`), and anti-diagonals (`row + col`) using **3 integers as bitmasks**!
- `available = ((1 << n) - 1) & ~(cols | diag1 | diag2)`
- Isolate lowest set bit: `bit = available & -available`
- Shift `diag1` left and `diag2` right on recursion: `(diag1 | bit) << 1`, `(diag2 | bit) >> 1`.

---

### Solution Approach (Step-by-Step)

1. Define `dfs(row, cols, diag1, diag2)`:
   - If `row == n`: return `1`.
   - Compute `avail = mask & ~(cols | diag1 | diag2)`.
   - While `avail`:
     - `bit = avail & -avail`, `avail ^= bit`.
     - `count += dfs(row + 1, cols | bit, (diag1 | bit) << 1, (diag2 | bit) >> 1)`.
   - Return `count`.

---

### Visual Algorithm Walkthrough

```
n = 4, mask = 1111 (binary)
row=0: try col 0 (0001) -> next row diag1=0010, diag2=0000 -> dead end
row=0: try col 1 (0010) -> finds 1 valid solution
row=0: try col 2 (0100) -> finds 1 valid solution
row=0: try col 3 (1000) -> dead end
Total = 2
```

---

### Solved Examples with Multiple Inputs

#### Example 1
- **Input:** `n = 4`
- **Output:** `2`

#### Example 2
- **Input:** `n = 1`
- **Output:** `1`

---

### Multi-Language Implementations

#### 1. Python 3 (Clean, Typed)
```python
class Solution:
    def totalNQueens(self, n: int) -> int:
        full_mask = (1 << n) - 1

        def dfs(row: int, cols: int, diag1: int, diag2: int) -> int:
            if row == n:
                return 1
            count = 0
            avail = full_mask & ~(cols | diag1 | diag2)
            while avail:
                bit = avail & -avail
                avail ^= bit
                count += dfs(row + 1, cols | bit, (diag1 | bit) << 1, (diag2 | bit) >> 1)
            return count

        return dfs(0, 0, 0, 0)
```

#### 2. C++ (C++17 / STL)
```cpp
class Solution {
    int fullMask_;
    int n_;

    int dfs(int row, int cols, int diag1, int diag2) {
        if (row == n_) return 1;
        int count = 0;
        int avail = fullMask_ & ~(cols | diag1 | diag2);
        while (avail) {
            int bit = avail & -avail;
            avail ^= bit;
            count += dfs(row + 1, cols | bit, (diag1 | bit) << 1, (diag2 | bit) >> 1);
        }
        return count;
    }

public:
    int totalNQueens(int n) {
        n_ = n;
        fullMask_ = (1 << n) - 1;
        return dfs(0, 0, 0, 0);
    }
};
```

#### 3. Java (Modern, Typed)
```java
class Solution {
    private int n;
    private int fullMask;

    public int totalNQueens(int n) {
        this.n = n;
        this.fullMask = (1 << n) - 1;
        return dfs(0, 0, 0, 0);
    }

    private int dfs(int row, int cols, int diag1, int diag2) {
        if (row == n) return 1;
        int count = 0;
        int avail = fullMask & ~(cols | diag1 | diag2);
        while (avail != 0) {
            int bit = avail & -avail;
            avail ^= bit;
            count += dfs(row + 1, cols | bit, (diag1 | bit) << 1, (diag2 | bit) >> 1);
        }
        return count;
    }
}
```

---

### Complexity Analysis

- **Time Complexity:** $O(N!)$ — Upper bound on valid queen placements, with $O(1)$ bitmask conflict checks.
- **Space Complexity:** $O(N)$ — Recursion depth.

---

### Takeaway Pattern & Interview Traps

1. **Masking with `full_mask`:** Shifting `diag1` left can set bits $\ge n$, so `& full_mask` is essential to keep `avail` within the $n$-bit board.
