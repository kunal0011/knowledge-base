---
date: "2026-11-27"
type: leetcode-solution
category: "Two Pointers"
folder: "02. Two Pointers"
title: "LeetCode 167: Two Sum II - Input Array Is Sorted"
tags:
  - leetcode
  - coding
  - two-pointers
  - binary-search
  - amazon
  - google
---

# LeetCode 167: Two Sum II - Input Array Is Sorted

**Target Companies:** Amazon, Google, Meta, Apple  
**Difficulty:** Medium  
**Topic:** Sorted Array Inward Two Pointers

---

### Problem Statement

Given a **1-indexed** array of integers `numbers` that is already **sorted in non-decreasing order**, find two numbers such that they add up to a specific `target` number.

Return the indices of the two numbers, `index1` and `index2`, **added by one** as an integer array `[index1, index2]` of length 2. You may not use the same element twice, and your solution must use only **constant extra space**.

---

### Input & Output Formats & Constraints

- **Input:** `numbers: List[int]`, `target: int`
- **Output:** `List[int]` (1-based indices)
- **Constraints:**
  - $2 \le \text{numbers.length} \le 3 \times 10^4$
  - $-1000 \le \text{numbers}[i] \le 1000$
  - `numbers` is sorted in non-decreasing order.
  - Exactly one solution exists.

---

### Key Idea & Intuition

Because `numbers` is sorted, place `left = 0` at the smallest value and `right = n - 1` at the largest:
- If `numbers[left] + numbers[right] > target`, the sum is too large; only decreasing `right` can reduce the sum.
- If `numbers[left] + numbers[right] < target`, the sum is too small; only increasing `left` can raise the sum.
- Each step eliminates an entire row/column of the pair matrix in $O(1)$, yielding $O(N)$ time and $O(1)$ space.

---

### Solution Approach (Step-by-Step)

1. Initialize `left = 0`, `right = len(numbers) - 1`.
2. While `left < right`:
   - `curr = numbers[left] + numbers[right]`.
   - If `curr == target`: return `[left + 1, right + 1]`.
   - If `curr < target`: `left += 1`.
   - Else: `right -= 1`.

---

### Visual Algorithm Walkthrough

```
numbers = [2, 7, 11, 15], target = 9
L=0 (2), R=3 (15): 2 + 15 = 17 > 9 -> R=2
L=0 (2), R=2 (11): 2 + 11 = 13 > 9 -> R=1
L=0 (2), R=1 (7):  2 + 7  = 9 == 9 -> return [1, 2]
```

---

### Solved Examples with Multiple Inputs

#### Example 1: Standard Sorted Array
- **Input:** `numbers = [2, 7, 11, 15], target = 9`
- **Output:** `[1, 2]`

#### Example 2: Negative Numbers
- **Input:** `numbers = [-1, 0], target = -1`
- **Output:** `[1, 2]`

---

### Multi-Language Implementations

#### 1. Python 3 (Clean, Typed)
```python
from typing import List

class Solution:
    def twoSum(self, numbers: List[int], target: int) -> List[int]:
        left, right = 0, len(numbers) - 1
        while left < right:
            curr = numbers[left] + numbers[right]
            if curr == target:
                return [left + 1, right + 1]
            if curr < target:
                left += 1
            else:
                right -= 1
        return []
```

#### 2. C++ (C++17 / STL)
```cpp
#include <vector>

class Solution {
public:
    std::vector<int> twoSum(const std::vector<int>& numbers, int target) {
        int left = 0, right = static_cast<int>(numbers.size()) - 1;
        while (left < right) {
            int curr = numbers[left] + numbers[right];
            if (curr == target) return {left + 1, right + 1};
            if (curr < target) ++left;
            else --right;
        }
        return {};
    }
};
```

#### 3. Java (Modern, Typed)
```java
class Solution {
    public int[] twoSum(int[] numbers, int target) {
        int left = 0, right = numbers.length - 1;
        while (left < right) {
            int curr = numbers[left] + numbers[right];
            if (curr == target) return new int[] { left + 1, right + 1 };
            if (curr < target) left++;
            else right--;
        }
        return new int[0];
    }
}
```

---

### Complexity Analysis

- **Time Complexity:** $O(N)$ — Each pointer moves at most $N$ steps total.
- **Space Complexity:** $O(1)$ — Strictly constant extra memory.

---

### Takeaway Pattern & Interview Traps

1. **1-Indexed Output:** Always return `[left + 1, right + 1]`, not 0-based indices.
2. **Foundation for 3Sum:** `LC 15 (3Sum)` reduces directly to fixing one element and running `Two Sum II` on the remaining sorted suffix.
