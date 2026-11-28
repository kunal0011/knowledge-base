---
date: "2026-11-27"
type: leetcode-solution
category: "Binary Search"
folder: "06. Binary Search"
title: "LeetCode 81: Search in Rotated Sorted Array II"
tags:
  - leetcode
  - coding
  - binary-search
  - array
  - amazon
  - meta
---

# LeetCode 81: Search in Rotated Sorted Array II

**Target Companies:** Amazon, Meta, Google, Microsoft  
**Difficulty:** Medium  
**Topic:** Binary Search in Rotated Array with Duplicates

---

### Problem Statement

There is an integer array `nums` sorted in non-decreasing order (not necessarily with **distinct** values), rotated at an unknown pivot index. Given `nums` and an integer `target`, return `true` *if `target` is in `nums`, or `false` otherwise*.

---

### Input & Output Formats & Constraints

- **Input:** `nums: List[int]`, `target: int`
- **Output:** `bool`
- **Constraints:**
  - $1 \le \text{nums.length} \le 5000$
  - $-10^4 \le \text{nums}[i], \text{target} \le 10^4$

---

### Key Idea & Intuition

In `LC 33` (distinct elements), comparing `nums[left] <= nums[mid]` always identifies which half is sorted.
With **duplicates**, we can hit `nums[left] == nums[mid] == nums[right]` (e.g., `[1, 0, 1, 1, 1]`), where neither half is provably sorted!
In that single ambiguous case, we simply shrink both ends: `left += 1; right -= 1`. Otherwise, one half is guaranteed sorted just like `LC 33`.

---

### Solution Approach (Step-by-Step)

1. Set `left = 0`, `right = len(nums) - 1`.
2. While `left <= right`:
   - `mid = (left + right) // 2`
   - If `nums[mid] == target`: return `True`.
   - If `nums[left] == nums[mid] == nums[right]`: `left += 1; right -= 1; continue`.
   - If `nums[left] <= nums[mid]` (left half sorted):
     - If `nums[left] <= target < nums[mid]`: `right = mid - 1` else `left = mid + 1`.
   - Else (right half sorted):
     - If `nums[mid] < target <= nums[right]`: `left = mid + 1` else `right = mid - 1`.
3. Return `False`.

---

### Visual Algorithm Walkthrough

```
nums = [1, 0, 1, 1, 1], target = 0
L=0, R=4, mid=2: nums[L]==nums[mid]==nums[R]==1 -> L=1, R=3
L=1, R=3, mid=2: nums[1]=0 <= nums[2]=1 (left sorted)
  0 <= 0 < 1 -> R=1
L=1, R=1, mid=1: nums[1]==0 -> True!
```

---

### Solved Examples with Multiple Inputs

#### Example 1
- **Input:** `nums = [2,5,6,0,0,1,2], target = 0`
- **Output:** `true`

#### Example 2
- **Input:** `nums = [2,5,6,0,0,1,2], target = 3`
- **Output:** `false`

---

### Multi-Language Implementations

#### 1. Python 3 (Clean, Typed)
```python
from typing import List

class Solution:
    def search(self, nums: List[int], target: int) -> bool:
        left, right = 0, len(nums) - 1
        while left <= right:
            mid = (left + right) // 2
            if nums[mid] == target:
                return True
            if nums[left] == nums[mid] == nums[right]:
                left += 1
                right -= 1
                continue
            if nums[left] <= nums[mid]:
                if nums[left] <= target < nums[mid]:
                    right = mid - 1
                else:
                    left = mid + 1
            else:
                if nums[mid] < target <= nums[right]:
                    left = mid + 1
                else:
                    right = mid - 1
        return False
```

#### 2. C++ (C++17 / STL)
```cpp
#include <vector>

class Solution {
public:
    bool search(const std::vector<int>& nums, int target) {
        int left = 0, right = static_cast<int>(nums.size()) - 1;
        while (left <= right) {
            int mid = left + (right - left) / 2;
            if (nums[mid] == target) return true;
            if (nums[left] == nums[mid] && nums[mid] == nums[right]) {
                ++left;
                --right;
                continue;
            }
            if (nums[left] <= nums[mid]) {
                if (nums[left] <= target && target < nums[mid]) right = mid - 1;
                else left = mid + 1;
            } else {
                if (nums[mid] < target && target <= nums[right]) left = mid + 1;
                else right = mid - 1;
            }
        }
        return false;
    }
};
```

#### 3. Java (Modern, Typed)
```java
class Solution {
    public boolean search(int[] nums, int target) {
        int left = 0, right = nums.length - 1;
        while (left <= right) {
            int mid = left + (right - left) / 2;
            if (nums[mid] == target) return true;
            if (nums[left] == nums[mid] && nums[mid] == nums[right]) {
                left++;
                right--;
                continue;
            }
            if (nums[left] <= nums[mid]) {
                if (nums[left] <= target && target < nums[mid]) right = mid - 1;
                else left = mid + 1;
            } else {
                if (nums[mid] < target && target <= nums[right]) left = mid + 1;
                else right = mid - 1;
            }
        }
        return false;
    }
}
```

---

### Complexity Analysis

- **Time Complexity:** $O(\log N)$ average, $O(N)$ worst case (when all elements are identical except one, e.g., `[1,1,1,0,1]`).
- **Space Complexity:** $O(1)$.

---

### Takeaway Pattern & Interview Traps

1. **Why Worst-Case $O(N)$ Is Unavoidable:** If `nums` is `[1, 1, ..., 1, 0, 1, ..., 1]`, any algorithm must inspect $\Omega(N)$ elements to find `0`. Mentioning this lower bound impresses interviewers.
