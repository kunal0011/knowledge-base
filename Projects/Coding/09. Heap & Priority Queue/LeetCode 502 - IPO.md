---
date: "2026-11-27"
type: leetcode-solution
category: "Heap & Priority Queue"
folder: "09. Heap & Priority Queue"
title: "LeetCode 502: IPO"
tags:
  - leetcode
  - coding
  - heap
  - greedy
  - sorting
  - google
  - amazon
---

# LeetCode 502: IPO

**Target Companies:** Google, Amazon, Microsoft  
**Difficulty:** Hard  
**Topic:** Two-Step Greedy Max-Heap (Capital-Sorted Projects)

---

### Problem Statement

Suppose LeetCode will start its IPO soon. You are given `n` projects where the $i$-th project has a pure profit `profits[i]` and a minimum capital of `capital[i]` is needed to start it.

Initially, you have `w` capital. When you finish a project, you will obtain its pure profit and the profit will be added to your total capital.

Pick a list of **at most `k`** distinct projects from given projects to maximize your final capital, and return *the final maximized capital*.

---

### Input & Output Formats & Constraints

- **Input:** `k: int`, `w: int`, `profits: List[int]`, `capital: List[int]`
- **Output:** `int`
- **Constraints:**
  - $1 \le k \le 10^5$, $0 \le w \le 10^9$
  - $1 \le n \le 10^5$
  - $0 \le \text{profits}[i] \le 10^4$, $0 \le \text{capital}[i] \le 10^9$

---

### Key Idea & Intuition

Since capital only **increases** (profits are $\ge 0$), any project that becomes affordable stays affordable forever.
Sort projects by `capital` ascending. In each of up to `k` rounds:
1. Push all newly affordable projects (`capital[i] <= w`) into a **Max-Heap** keyed by `profits[i]`.
2. Pop the single most profitable project and add its profit to `w`.

---

### Solution Approach (Step-by-Step)

1. Pair and sort `projects = sorted(zip(capital, profits))`.
2. Maintain pointer `idx = 0` and max-heap `max_heap = []` (store `-profit` in Python).
3. Loop `k` times:
   - While `idx < n and projects[idx][0] <= w`: push `-projects[idx][1]`, `idx += 1`.
   - If `not max_heap`: break (no affordable projects left).
   - `w += -heapq.heappop(max_heap)`.
4. Return `w`.

---

### Visual Algorithm Walkthrough

```
k = 2, w = 0, profits = [1, 2, 3], capital = [0, 1, 1]
Sorted: [(0, 1), (1, 2), (1, 3)]

Round 1 (w=0): push (0,1) -> heap=[1] -> pop 1 -> w = 1
Round 2 (w=1): push (1,2), (1,3) -> heap=[3, 2] -> pop 3 -> w = 4
Output: 4
```

---

### Solved Examples with Multiple Inputs

#### Example 1
- **Input:** `k = 2, w = 0, profits = [1,2,3], capital = [0,1,1]`
- **Output:** `4`

#### Example 2
- **Input:** `k = 3, w = 0, profits = [1,2,3], capital = [0,1,2]`
- **Output:** `6`

---

### Multi-Language Implementations

#### 1. Python 3 (Clean, Typed)
```python
import heapq
from typing import List

class Solution:
    def findMaximizedCapital(self, k: int, w: int, profits: List[int], capital: List[int]) -> int:
        projects = sorted(zip(capital, profits))
        n = len(projects)
        idx = 0
        max_heap: List[int] = []

        for _ in range(k):
            while idx < n and projects[idx][0] <= w:
                heapq.heappush(max_heap, -projects[idx][1])
                idx += 1
            if not max_heap:
                break
            w -= heapq.heappop(max_heap)

        return w
```

#### 2. C++ (C++17 / STL)
```cpp
#include <algorithm>
#include <queue>
#include <utility>
#include <vector>

class Solution {
public:
    int findMaximizedCapital(int k, int w, const std::vector<int>& profits, const std::vector<int>& capital) {
        int n = static_cast<int>(profits.size());
        std::vector<std::pair<int, int>> projects(n);
        for (int i = 0; i < n; ++i) {
            projects[i] = {capital[i], profits[i]};
        }
        std::sort(projects.begin(), projects.end());

        std::priority_queue<int> maxHeap;
        int idx = 0;
        for (int step = 0; step < k; ++step) {
            while (idx < n && projects[idx].first <= w) {
                maxHeap.push(projects[idx].second);
                ++idx;
            }
            if (maxHeap.empty()) break;
            w += maxHeap.top();
            maxHeap.pop();
        }
        return w;
    }
};
```

#### 3. Java (Modern, Typed)
```java
import java.util.Arrays;
import java.util.Collections;
import java.util.PriorityQueue;

class Solution {
    public int findMaximizedCapital(int k, int w, int[] profits, int[] capital) {
        int n = profits.length;
        int[][] projects = new int[n][2];
        for (int i = 0; i < n; i++) {
            projects[i][0] = capital[i];
            projects[i][1] = profits[i];
        }
        Arrays.sort(projects, (a, b) -> Integer.compare(a[0], b[0]));

        PriorityQueue<Integer> maxHeap = new PriorityQueue<>(Collections.reverseOrder());
        int idx = 0;
        for (int step = 0; step < k; step++) {
            while (idx < n && projects[idx][0] <= w) {
                maxHeap.offer(projects[idx++][1]);
            }
            if (maxHeap.isEmpty()) break;
            w += maxHeap.poll();
        }
        return w;
    }
}
```

---

### Complexity Analysis

- **Time Complexity:** $O(N \log N + K \log N)$ — Sorting projects + each project pushed/popped at most once.
- **Space Complexity:** $O(N)$ — Project pairs and heap.

---

### Takeaway Pattern & Interview Traps

1. **Two-Heap Variant:** If `k` is huge ($10^5$) and `n` is small, `if max_heap.empty(): break` prevents $O(K)$ wasted iterations.
