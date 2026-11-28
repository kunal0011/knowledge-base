---
date: "2026-11-27"
type: leetcode-solution
category: "Binary Search"
folder: "06. Binary Search"
title: "LeetCode 240: Search a 2D Matrix II"
tags:
  - leetcode
  - coding
  - binary-search
  - matrix
  - amazon
  - google
---

# LeetCode 240: Search a 2D Matrix II

**Target Companies:** Amazon, Google, Microsoft, Apple  
**Difficulty:** Medium  
**Topic:** Staircase Search (Saddleback Reduction)

---

### Problem Statement

Write an efficient algorithm that searches for a value `target` in an `m x n` integer matrix `matrix`. This matrix has the following properties:
- Integers in each row are sorted in ascending from left to right.
- Integers in each column are sorted in ascending from top to bottom.

---

### Input & Output Formats & Constraints

- **Input:** `matrix: List[List[int]]`, `target: int`
- **Output:** `bool`
- **Constraints:**
  - $1 \le m, n \le 300$
  - $-10^9 \le \text{matrix}[i][j], \text{target} \le 10^9$

---

### Key Idea & Intuition

Start at the **top-right corner** `(0, n - 1)` (or bottom-left `(m - 1, 0)`).
At `(r, c)`:
- Moving **left** (`c -= 1`) strictly decreases values.
- Moving **down** (`r += 1`) strictly increases values.
Thus, comparing `matrix[r][c]` to `target` eliminates an entire row or column in $O(1)$!

---

### Solution Approach (Step-by-Step)

1. Start at `r = 0`, `c = len(matrix[0]) - 1`.
2. While `r < len(matrix)` and `c >= 0`:
   - If `matrix[r][c] == target`: return `True`.
   - If `matrix[r][c] > target`: `c -= 1` (eliminate column `c`).
   - Else: `r += 1` (eliminate row `r`).
3. Return `False`.

---

### Visual Algorithm Walkthrough

```
matrix = [[ 1,  4,  7, 11],
          [ 2,  5,  8, 12],
          [ 3,  6,  9, 16]]   target = 5

Start (0,3)=11 > 5 -> c=2
      (0,2)=7  > 5 -> c=1
      (0,1)=4  < 5 -> r=1
      (1,1)=5 == 5 -> True!
```

---

### Solved Examples with Multiple Inputs

#### Example 1: Found
- **Input:** `target = 5`
- **Output:** `true`

#### Example 2: Not Found
- **Input:** `target = 20`
- **Output:** `false`

---

### Multi-Language Implementations

#### 1. Python 3 (Clean, Typed)
```python
from typing import List

class Solution:
    def searchMatrix(self, matrix: List[List[int]], target: int) -> bool:
        m, n = len(matrix), len(matrix[0])
        r, c = 0, n - 1
        while r < m and c >= 0:
            val = matrix[r][c]
            if val == target:
                return True
            if val > target:
                c -= 1
            else:
                r += 1
        return False
```

#### 2. C++ (C++17 / STL)
```cpp
#include <vector>

class Solution {
public:
    bool searchMatrix(const std::vector<std::vector<int>>& matrix, int target) {
        int m = matrix.size(), n = matrix[0].size();
        int r = 0, c = n - 1;
        while (r < m && c >= 0) {
            if (matrix[r][c] == target) return true;
            if (matrix[r][c] > target) --c;
            else ++r;
        }
        return false;
    }
};
```

#### 3. Java (Modern, Typed)
```java
class Solution {
    public boolean searchMatrix(int[][] matrix, int target) {
        int m = matrix.length, n = matrix[0].length;
        int r = 0, c = n - 1;
        while (r < m && c >= 0) {
            if (matrix[r][c] == target) return true;
            if (matrix[r][c] > target) c--;
            else r++;
        }
        return false;
    }
}
```

---

### Complexity Analysis

- **Time Complexity:** $O(M + N)$ — Each step either increments `r` or decrements `c`, at most $M + N$ steps total.
- **Space Complexity:** $O(1)$.

---

### Takeaway Pattern & Interview Traps

1. **Contrast with `LC 74`:** In `LC 74`, the entire matrix is flattened-sorted so binary search takes $O(\log(MN))$. Here, rows and columns are only independently sorted, so $O(M + N)$ staircase search beats row-wise binary search $O(M \log N)$ when $M \approx N$.
