---
date: "2026-11-27"
type: leetcode-solution
category: "Two Pointers"
folder: "02. Two Pointers"
title: "LeetCode 88: Merge Sorted Array"
tags:
  - leetcode
  - coding
  - two-pointers
  - sorting
  - meta
  - google
---

# LeetCode 88: Merge Sorted Array

**Target Companies:** Meta (#1 Most Asked), Google, Amazon, Microsoft  
**Difficulty:** Easy  
**Topic:** Reverse Three-Pointer In-Place Merge

---

### Problem Statement

You are given two integer arrays `nums1` and `nums2`, sorted in **non-decreasing order**, and two integers `m` and `n`, representing the number of elements in `nums1` and `nums2` respectively.

Merge `nums1` and `nums2` into a single array sorted in **non-decreasing order**. The final sorted array should be stored **inside the array `nums1`**, which has a length of `m + n`.

---

### Input & Output Formats & Constraints

- **Input:** `nums1: List[int]`, `m: int`, `nums2: List[int]`, `n: int`
- **Output:** `None` (modifies `nums1` in-place)
- **Constraints:**
  - `nums1.length == m + n`, `nums2.length == n`
  - $0 \le m, n \le 200$
  - $-10^9 \le \text{nums1}[i], \text{nums2}[j] \le 10^9$

---

### Key Idea & Intuition

Merging from the **front** (`0`) would overwrite unread elements in `nums1`.
Because `nums1` has `n` empty slots at the **back**, merge from **right to left** (`m + n - 1` down to `0`), placing the larger of `nums1[p1]` and `nums2[p2]` at `write_idx`.

---

### Solution Approach (Step-by-Step)

1. Set `p1 = m - 1`, `p2 = n - 1`, `write = m + n - 1`.
2. While `p2 >= 0`:
   - If `p1 >= 0 and nums1[p1] > nums2[p2]`:
     - `nums1[write] = nums1[p1]`; `p1 -= 1`
   - Else:
     - `nums1[write] = nums2[p2]`; `p2 -= 1`
   - `write -= 1`.
3. Note: If `p2 < 0` first, remaining elements in `nums1[0..p1]` are already in their final sorted positions!

---

### Visual Algorithm Walkthrough

```
nums1 = [1, 2, 3, 0, 0, 0], m = 3
nums2 = [2, 5, 6],          n = 3

p1=2 (3), p2=2 (6), write=5 -> nums1[5] = 6
p1=2 (3), p2=1 (5), write=4 -> nums1[4] = 5
p1=2 (3), p2=0 (2), write=3 -> nums1[3] = 3
p1=1 (2), p2=0 (2), write=2 -> nums1[2] = 2
p2 < 0 -> Done! nums1 = [1, 2, 2, 3, 5, 6]
```

---

### Solved Examples with Multiple Inputs

#### Example 1: Standard Merge
- **Input:** `nums1 = [1,2,3,0,0,0], m = 3, nums2 = [2,5,6], n = 3`
- **Output:** `[1,2,2,3,5,6]`

#### Example 2: `nums1` Empty (`m = 0`)
- **Input:** `nums1 = [0], m = 0, nums2 = [1], n = 1`
- **Output:** `[1]`

---

### Multi-Language Implementations

#### 1. Python 3 (Clean, Typed)
```python
from typing import List

class Solution:
    def merge(self, nums1: List[int], m: int, nums2: List[int], n: int) -> None:
        p1, p2, write = m - 1, n - 1, m + n - 1
        while p2 >= 0:
            if p1 >= 0 and nums1[p1] > nums2[p2]:
                nums1[write] = nums1[p1]
                p1 -= 1
            else:
                nums1[write] = nums2[p2]
                p2 -= 1
            write -= 1
```

#### 2. C++ (C++17 / STL)
```cpp
#include <vector>

class Solution {
public:
    void merge(std::vector<int>& nums1, int m, const std::vector<int>& nums2, int n) {
        int p1 = m - 1, p2 = n - 1, write = m + n - 1;
        while (p2 >= 0) {
            if (p1 >= 0 && nums1[p1] > nums2[p2]) {
                nums1[write--] = nums1[p1--];
            } else {
                nums1[write--] = nums2[p2--];
            }
        }
    }
};
```

#### 3. Java (Modern, Typed)
```java
class Solution {
    public void merge(int[] nums1, int m, int[] nums2, int n) {
        int p1 = m - 1, p2 = n - 1, write = m + n - 1;
        while (p2 >= 0) {
            if (p1 >= 0 && nums1[p1] > nums2[p2]) {
                nums1[write--] = nums1[p1--];
            } else {
                nums1[write--] = nums2[p2--];
            }
        }
    }
}
```

---

### Complexity Analysis

- **Time Complexity:** $O(M + N)$ — Single backward pass.
- **Space Complexity:** $O(1)$ — Strictly in-place.

---

### Takeaway Pattern & Interview Traps

1. **Loop on `p2 >= 0`:** Looping only while `p2 >= 0` automatically handles `m = 0` (copies all of `nums2`) and `n = 0` (terminates immediately).
