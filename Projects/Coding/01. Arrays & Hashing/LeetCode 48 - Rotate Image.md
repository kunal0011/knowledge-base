---
date: "2026-11-27"
type: leetcode-solution
category: "Arrays & Hashing"
folder: "01. Arrays & Hashing"
title: "LeetCode 48: Rotate Image"
tags:
  - leetcode
  - coding
  - arrays-and-hashing
  - matrix
  - amazon
  - meta
---

# LeetCode 48: Rotate Image

**Target Companies:** Amazon, Meta, Apple, Microsoft, Google  
**Difficulty:** Medium  
**Topic:** In-Place Matrix Transformation (Transpose + Reverse)

---

### Problem Statement

You are given an $n \times n$ 2D `matrix` representing an image, rotate the image by **90 degrees (clockwise)**.

You have to rotate the image **in-place**, which means you have to modify the input 2D matrix directly. **DO NOT** allocate another 2D matrix and do the rotation.

---

### Input & Output Formats & Constraints

- **Input:** `matrix: List[List[int]]` ($n \times n$)
- **Output:** `None` (modified in-place)
- **Constraints:**
  - $1 \le n \le 20$
  - $-1000 \le \text{matrix}[i][j] \le 1000$

---

### Key Idea & Intuition

A $90^\circ$ clockwise rotation maps $(r, c) \to (c, n - 1 - r)$.
We can decompose this linear transformation into two simple in-place steps:
1. **Transpose** across the main diagonal: $(r, c) \leftrightarrow (c, r)$.
2. **Reverse** each row horizontally: $(c, r) \to (c, n - 1 - r)$.

---

### Solution Approach (Step-by-Step)

1. Loop `r` from `0` to `n - 1` and `c` from `r + 1` to `n - 1`:
   - Swap `matrix[r][c]` and `matrix[c][r]`.
2. For each row `r` in `0 .. n - 1`:
   - Reverse `matrix[r]` in-place.

---

### Visual Algorithm Walkthrough

```
Original:        Transpose:       Reverse Rows:
1  2  3          1  4  7          7  4  1
4  5  6    ->    2  5  8    ->    8  5  2
7  8  9          3  6  9          9  6  3
```

---

### Solved Examples with Multiple Inputs

#### Example 1: 3x3 Matrix
- **Input:** `[[1,2,3],[4,5,6],[7,8,9]]`
- **Output:** `[[7,4,1],[8,5,2],[9,6,3]]`

#### Example 2: 1x1 Matrix
- **Input:** `[[1]]`
- **Output:** `[[1]]`

---

### Multi-Language Implementations

#### 1. Python 3 (Clean, Typed)
```python
from typing import List

class Solution:
    def rotate(self, matrix: List[List[int]]) -> None:
        n = len(matrix)
        for r in range(n):
            for c in range(r + 1, n):
                matrix[r][c], matrix[c][r] = matrix[c][r], matrix[r][c]
        for row in matrix:
            row.reverse()
```

#### 2. C++ (C++17 / STL)
```cpp
#include <algorithm>
#include <vector>

class Solution {
public:
    void rotate(std::vector<std::vector<int>>& matrix) {
        int n = matrix.size();
        for (int r = 0; r < n; ++r) {
            for (int c = r + 1; c < n; ++c) {
                std::swap(matrix[r][c], matrix[c][r]);
            }
        }
        for (auto& row : matrix) {
            std::reverse(row.begin(), row.end());
        }
    }
};
```

#### 3. Java (Modern, Typed)
```java
class Solution {
    public void rotate(int[][] matrix) {
        int n = matrix.length;
        for (int r = 0; r < n; r++) {
            for (int c = r + 1; c < n; c++) {
                int tmp = matrix[r][c];
                matrix[r][c] = matrix[c][r];
                matrix[c][r] = tmp;
            }
        }
        for (int r = 0; r < n; r++) {
            int left = 0, right = n - 1;
            while (left < right) {
                int tmp = matrix[r][left];
                matrix[r][left++] = matrix[r][right];
                matrix[r][right--] = tmp;
            }
        }
    }
}
```

---

### Complexity Analysis

- **Time Complexity:** $O(N^2)$ — Each cell is touched at most twice.
- **Space Complexity:** $O(1)$ — Strictly in-place.

---

### Takeaway Pattern & Interview Traps

1. **Counter-Clockwise Rotation ($90^\circ$ CCW):** Reverse each row first, then transpose (or transpose first, then reverse columns).
2. **Upper Triangle Only:** In the transpose loop, always start `c` at `r + 1` (not `0`), otherwise you swap every pair twice and undo the transpose!
