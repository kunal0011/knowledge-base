---
date: "2026-11-27"
type: leetcode-solution
category: "Arrays & Hashing"
folder: "01. Arrays & Hashing"
title: "LeetCode 54: Spiral Matrix"
tags:
  - leetcode
  - coding
  - arrays-and-hashing
  - matrix
  - simulation
  - amazon
  - google
---

# LeetCode 54: Spiral Matrix

**Target Companies:** Amazon, Google, Microsoft, Meta, Apple  
**Difficulty:** Medium  
**Topic:** Matrix Boundary Simulation

---

### Problem Statement

Given an `m x n` `matrix`, return *all elements of the `matrix` in spiral order*.

---

### Input & Output Formats & Constraints

- **Input:** `matrix: List[List[int]]`
- **Output:** `List[int]`
- **Constraints:**
  - $1 \le m, n \le 10$
  - $-100 \le \text{matrix}[i][j] \le 100$

---

### Key Idea & Intuition

Maintain four shrinking boundaries: `top`, `bottom`, `left`, `right`.
Traverse one full perimeter layer at a time:
1. Top row: `left -> right`, then `top += 1`.
2. Right col: `top -> bottom`, then `right -= 1`.
3. Bottom row (only if `top <= bottom`): `right -> left`, then `bottom -= 1`.
4. Left col (only if `left <= right`): `bottom -> top`, then `left += 1`.

---

### Solution Approach (Step-by-Step)

1. Initialize `top = 0, bottom = m - 1, left = 0, right = n - 1`.
2. Loop `while top <= bottom and left <= right`:
   - Append top row, increment `top`.
   - Append right column, decrement `right`.
   - Guard `if top <= bottom:` before traversing bottom row; decrement `bottom`.
   - Guard `if left <= right:` before traversing left column; increment `left`.
3. Return `res`.

---

### Visual Algorithm Walkthrough

```
matrix = [[1, 2, 3],
          [4, 5, 6],
          [7, 8, 9]]

Layer 1: top=0, bottom=2, left=0, right=2
  Top:    1, 2, 3  -> top=1
  Right:  6, 9     -> right=1
  Bottom: 8, 7     -> bottom=1
  Left:   4        -> left=1

Layer 2: top=1, bottom=1, left=1, right=1
  Top:    5        -> top=2 (loop ends)

Output: [1, 2, 3, 6, 9, 8, 7, 4, 5]
```

---

### Solved Examples with Multiple Inputs

#### Example 1: Rectangular 3x4 Matrix
- **Input:** `[[1,2,3,4],[5,6,7,8],[9,10,11,12]]`
- **Output:** `[1,2,3,4,8,12,11,10,9,5,6,7]`

#### Example 2: Single Row
- **Input:** `[[1, 2, 3]]`
- **Output:** `[1, 2, 3]` (guard `if top <= bottom` prevents re-reading row 0 backward!)

---

### Multi-Language Implementations

#### 1. Python 3 (Clean, Typed)
```python
from typing import List

class Solution:
    def spiralOrder(self, matrix: List[List[int]]) -> List[int]:
        res: List[int] = []
        top, bottom = 0, len(matrix) - 1
        left, right = 0, len(matrix[0]) - 1

        while top <= bottom and left <= right:
            for c in range(left, right + 1):
                res.append(matrix[top][c])
            top += 1

            for r in range(top, bottom + 1):
                res.append(matrix[r][right])
            right -= 1

            if top <= bottom:
                for c in range(right, left - 1, -1):
                    res.append(matrix[bottom][c])
                bottom -= 1

            if left <= right:
                for r in range(bottom, top - 1, -1):
                    res.append(matrix[r][left])
                left += 1

        return res
```

#### 2. C++ (C++17 / STL)
```cpp
#include <vector>

class Solution {
public:
    std::vector<int> spiralOrder(const std::vector<std::vector<int>>& matrix) {
        std::vector<int> res;
        int top = 0, bottom = static_cast<int>(matrix.size()) - 1;
        int left = 0, right = static_cast<int>(matrix[0].size()) - 1;

        while (top <= bottom && left <= right) {
            for (int c = left; c <= right; ++c) res.push_back(matrix[top][c]);
            ++top;
            for (int r = top; r <= bottom; ++r) res.push_back(matrix[r][right]);
            --right;
            if (top <= bottom) {
                for (int c = right; c >= left; --c) res.push_back(matrix[bottom][c]);
                --bottom;
            }
            if (left <= right) {
                for (int r = bottom; r >= top; --r) res.push_back(matrix[r][left]);
                ++left;
            }
        }
        return res;
    }
};
```

#### 3. Java (Modern, Typed)
```java
import java.util.ArrayList;
import java.util.List;

class Solution {
    public List<Integer> spiralOrder(int[][] matrix) {
        List<Integer> res = new ArrayList<>();
        int top = 0, bottom = matrix.length - 1;
        int left = 0, right = matrix[0].length - 1;

        while (top <= bottom && left <= right) {
            for (int c = left; c <= right; c++) res.add(matrix[top][c]);
            top++;
            for (int r = top; r <= bottom; r++) res.add(matrix[r][right]);
            right--;
            if (top <= bottom) {
                for (int c = right; c >= left; c--) res.add(matrix[bottom][c]);
                bottom--;
            }
            if (left <= right) {
                for (int r = bottom; r >= top; r--) res.add(matrix[r][left]);
                left++;
            }
        }
        return res;
    }
}
```

---

### Complexity Analysis

- **Time Complexity:** $O(M \cdot N)$ — Every element is visited exactly once.
- **Space Complexity:** $O(1)$ auxiliary space (excluding output list).

---

### Takeaway Pattern & Interview Traps

1. **The Two Guards (`if top <= bottom` and `if left <= right`):** The #1 bug in interviews is forgetting these checks for non-square matrices (e.g. $1 \times N$ or $M \times 1$), causing duplicate elements in the output.
