---
date: "2026-11-27"
type: leetcode-solution
category: "Greedy"
folder: "13. Greedy"
title: "LeetCode 252: Meeting Rooms"
tags:
  - leetcode
  - coding
  - greedy
  - intervals
  - sorting
  - meta
  - amazon
---

# LeetCode 252: Meeting Rooms

**Target Companies:** Meta, Amazon, Google, Bloomberg  
**Difficulty:** Easy  
**Topic:** Interval Sorting & Adjacent Overlap Check

---

### Problem Statement

Given an array of meeting time `intervals` where `intervals[i] = [start_i, end_i]`, determine if a person could attend all meetings.

---

### Input & Output Formats & Constraints

- **Input:** `intervals: List[List[int]]`
- **Output:** `bool`
- **Constraints:**
  - $0 \le \text{intervals.length} \le 10^4$
  - $0 \le \text{start}_i < \text{end}_i \le 10^6$

---

### Key Idea & Intuition

Sort all meetings by their **start time**. A person can attend all meetings if and only if no two adjacent meetings overlap (`intervals[i][0] < intervals[i - 1][1]`). Note that `[0, 8]` and `[8, 10]` do **not** conflict.

---

### Solution Approach (Step-by-Step)

1. Sort `intervals` by start time `x[0]`.
2. For `i` from `1` to `len(intervals) - 1`:
   - If `intervals[i][0] < intervals[i - 1][1]`: return `False`.
3. Return `True`.

---

### Visual Algorithm Walkthrough

```
intervals = [[7, 10], [2, 4]]
Sorted: [[2, 4], [7, 10]]
Check: 7 < 4? False -> True!
```

---

### Solved Examples with Multiple Inputs

#### Example 1: Overlap
- **Input:** `[[0,30],[5,10],[15,20]]`
- **Output:** `false`

#### Example 2: Back-to-Back
- **Input:** `[[7,10],[2,4],[4,7]]`
- **Output:** `true`

---

### Multi-Language Implementations

#### 1. Python 3 (Clean, Typed)
```python
from typing import List

class Solution:
    def canAttendMeetings(self, intervals: List[List[int]]) -> bool:
        intervals.sort(key=lambda x: x[0])
        for i in range(1, len(intervals)):
            if intervals[i][0] < intervals[i - 1][1]:
                return False
        return True
```

#### 2. C++ (C++17 / STL)
```cpp
#include <algorithm>
#include <vector>

class Solution {
public:
    bool canAttendMeetings(std::vector<std::vector<int>>& intervals) {
        std::sort(intervals.begin(), intervals.end(),
                  [](const auto& a, const auto& b) { return a[0] < b[0]; });
        for (size_t i = 1; i < intervals.size(); ++i) {
            if (intervals[i][0] < intervals[i - 1][1]) return false;
        }
        return true;
    }
};
```

#### 3. Java (Modern, Typed)
```java
import java.util.Arrays;

class Solution {
    public boolean canAttendMeetings(int[][] intervals) {
        Arrays.sort(intervals, (a, b) -> Integer.compare(a[0], b[0]));
        for (int i = 1; i < intervals.length; i++) {
            if (intervals[i][0] < intervals[i - 1][1]) return false;
        }
        return true;
    }
}
```

---

### Complexity Analysis

- **Time Complexity:** $O(N \log N)$ — Dominated by sorting.
- **Space Complexity:** $O(1)$ auxiliary (or $O(\log N)$ / $O(N)$ depending on sort implementation).

---

### Takeaway Pattern & Interview Traps

1. **Follow-up (`LC 253: Meeting Rooms II`):** Instead of returning `False` on conflict, count the minimum number of conference rooms using a min-heap of end times or two sorted arrays of starts/ends.
