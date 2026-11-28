---
date: "2026-11-27"
type: leetcode-solution
category: "Greedy"
folder: "13. Greedy"
title: "LeetCode 57: Insert Interval"
tags:
  - leetcode
  - coding
  - greedy
  - intervals
  - google
  - meta
---

# LeetCode 57: Insert Interval

**Target Companies:** Google (#1 Interval Classic), Meta, LinkedIn, Amazon  
**Difficulty:** Medium  
**Topic:** Three-Phase Linear Interval Merge

---

### Problem Statement

You are given an array of non-overlapping intervals `intervals` where `intervals[i] = [start_i, end_i]` represent the start and the end of the $i$-th interval and `intervals` is sorted in ascending order by `start_i`. You are also given an interval `newInterval = [start, end]`.

Insert `newInterval` into `intervals` such that `intervals` is still sorted in ascending order by `start_i` and `intervals` still does not have any overlapping intervals (merge overlapping intervals if necessary).

---

### Input & Output Formats & Constraints

- **Input:** `intervals: List[List[int]]`, `newInterval: List[int]`
- **Output:** `List[List[int]]`
- **Constraints:**
  - $0 \le \text{intervals.length} \le 10^4$
  - $0 \le \text{start}_i \le \text{end}_i \le 10^5$

---

### Key Idea & Intuition

Because `intervals` is **already sorted and non-overlapping**, we don't need $O(N \log N)$ sorting! We process in three clean linear phases:
1. **Strictly Before:** Add all intervals ending before `newInterval[0]` (`interval[1] < newInterval[0]`).
2. **Overlapping:** Merge all intervals starting at or before `newInterval[1]` (`interval[0] <= newInterval[1]`) into `newInterval` by taking `min(start)` and `max(end)`, then append `newInterval`.
3. **Strictly After:** Append all remaining intervals.

---

### Solution Approach (Step-by-Step)

1. Initialize `res = []`, `i = 0`, `n = len(intervals)`.
2. Phase 1: `while i < n and intervals[i][1] < newInterval[0]: res.append(intervals[i]); i += 1`.
3. Phase 2: `while i < n and intervals[i][0] <= newInterval[1]:` update `newInterval = [min(...), max(...)]`, `i += 1`. Then `res.append(newInterval)`.
4. Phase 3: `while i < n: res.append(intervals[i]); i += 1`.
5. Return `res`.

---

### Visual Algorithm Walkthrough

```
intervals = [[1,2], [3,5], [6,7], [8,10], [12,16]], new = [4,8]
Phase 1: [1,2] (2 < 4) -> res=[[1,2]]
Phase 2: [3,5] (3 <= 8) -> new=[3,8]
         [6,7] (6 <= 8) -> new=[3,8]
         [8,10](8 <= 8) -> new=[3,10]
         append [3,10]
Phase 3: [12,16] -> res=[[1,2], [3,10], [12,16]]
```

---

### Solved Examples with Multiple Inputs

#### Example 1
- **Input:** `intervals = [[1,3],[6,9]], newInterval = [2,5]`
- **Output:** `[[1,5],[6,9]]`

#### Example 2: Empty List
- **Input:** `intervals = [], newInterval = [5,7]`
- **Output:** `[[5,7]]`

---

### Multi-Language Implementations

#### 1. Python 3 (Clean, Typed)
```python
from typing import List

class Solution:
    def insert(self, intervals: List[List[int]], newInterval: List[int]) -> List[List[int]]:
        res: List[List[int]] = []
        i, n = 0, len(intervals)

        while i < n and intervals[i][1] < newInterval[0]:
            res.append(intervals[i])
            i += 1

        while i < n and intervals[i][0] <= newInterval[1]:
            newInterval[0] = min(newInterval[0], intervals[i][0])
            newInterval[1] = max(newInterval[1], intervals[i][1])
            i += 1
        res.append(newInterval)

        while i < n:
            res.append(intervals[i])
            i += 1

        return res
```

#### 2. C++ (C++17 / STL)
```cpp
#include <algorithm>
#include <vector>

class Solution {
public:
    std::vector<std::vector<int>> insert(const std::vector<std::vector<int>>& intervals,
                                         std::vector<int> newInterval) {
        std::vector<std::vector<int>> res;
        size_t i = 0, n = intervals.size();

        while (i < n && intervals[i][1] < newInterval[0]) {
            res.push_back(intervals[i++]);
        }
        while (i < n && intervals[i][0] <= newInterval[1]) {
            newInterval[0] = std::min(newInterval[0], intervals[i][0]);
            newInterval[1] = std::max(newInterval[1], intervals[i][1]);
            ++i;
        }
        res.push_back(newInterval);
        while (i < n) {
            res.push_back(intervals[i++]);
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
    public int[][] insert(int[][] intervals, int[] newInterval) {
        List<int[]> res = new ArrayList<>();
        int i = 0, n = intervals.length;

        while (i < n && intervals[i][1] < newInterval[0]) {
            res.add(intervals[i++]);
        }
        while (i < n && intervals[i][0] <= newInterval[1]) {
            newInterval[0] = Math.min(newInterval[0], intervals[i][0]);
            newInterval[1] = Math.max(newInterval[1], intervals[i][1]);
            i++;
        }
        res.add(newInterval);
        while (i < n) {
            res.add(intervals[i++]);
        }
        return res.toArray(new int[res.size()][]);
    }
}
```

---

### Complexity Analysis

- **Time Complexity:** $O(N)$ — Single linear pass.
- **Space Complexity:** $O(N)$ for the output list ($O(1)$ auxiliary).

---

### Takeaway Pattern & Interview Traps

1. **Boundary Touching (`<=` vs `<`):** Closed intervals `[1, 2]` and `[2, 3]` overlap at `2`, so Phase 2 uses `intervals[i][0] <= newInterval[1]`.
