---
date: "2026-11-27"
type: leetcode-solution
category: "Dynamic Programming"
folder: "12. Dynamic Programming"
title: "LeetCode 746: Min Cost Climbing Stairs"
tags:
  - leetcode
  - coding
  - dynamic-programming
  - array
  - amazon
  - google
---

# LeetCode 746: Min Cost Climbing Stairs

**Target Companies:** Amazon, Google, Microsoft, Apple  
**Difficulty:** Easy  
**Topic:** 1D Space-Optimized Fibonacci DP

---

### Problem Statement

You are given an integer array `cost` where `cost[i]` is the cost of the $i$-th step on a staircase. Once you pay the cost, you can either climb one or two steps.

You can either start from the step with index `0`, or the step with index `1`. Return *the minimum cost to reach the top of the floor* (index `len(cost)`).

---

### Input & Output Formats & Constraints

- **Input:** `cost: List[int]`
- **Output:** `int`
- **Constraints:**
  - $2 \le \text{cost.length} \le 1000$
  - $0 \le \text{cost}[i] \le 999$

---

### Key Idea & Intuition

Let `dp[i]` be the minimum cost to **reach** step `i` (before paying `cost[i]`).
- `dp[0] = 0`, `dp[1] = 0` (we can start at step 0 or 1 for free).
- `dp[i] = min(dp[i - 1] + cost[i - 1], dp[i - 2] + cost[i - 2])`.
Since `dp[i]` only depends on the previous two states, we only need two variables `prev2` and `prev1`!

---

### Solution Approach (Step-by-Step)

1. Initialize `prev2 = 0`, `prev1 = 0`.
2. For `i` from `2` to `len(cost)`:
   - `curr = min(prev1 + cost[i - 1], prev2 + cost[i - 2])`
   - `prev2, prev1 = prev1, curr`
3. Return `prev1`.

---

### Visual Algorithm Walkthrough

```
cost = [10, 15, 20]
i=2: min(0+15, 0+10) = 10 -> prev2=0, prev1=10
i=3: min(10+20, 0+15) = 15 -> prev2=10, prev1=15
Output: 15 (start at index 1, pay 15, jump 2 steps to top!)
```

---

### Solved Examples with Multiple Inputs

#### Example 1
- **Input:** `cost = [10, 15, 20]`
- **Output:** `15`

#### Example 2
- **Input:** `cost = [1,100,1,1,1,100,1,1,100,1]`
- **Output:** `6`

---

### Multi-Language Implementations

#### 1. Python 3 (Clean, Typed)
```python
from typing import List

class Solution:
    def minCostClimbingStairs(self, cost: List[int]) -> int:
        prev2 = prev1 = 0
        for i in range(2, len(cost) + 1):
            curr = min(prev1 + cost[i - 1], prev2 + cost[i - 2])
            prev2, prev1 = prev1, curr
        return prev1
```

#### 2. C++ (C++17 / STL)
```cpp
#include <algorithm>
#include <vector>

class Solution {
public:
    int minCostClimbingStairs(const std::vector<int>& cost) {
        int prev2 = 0, prev1 = 0;
        for (size_t i = 2; i <= cost.size(); ++i) {
            int curr = std::min(prev1 + cost[i - 1], prev2 + cost[i - 2]);
            prev2 = prev1;
            prev1 = curr;
        }
        return prev1;
    }
};
```

#### 3. Java (Modern, Typed)
```java
class Solution {
    public int minCostClimbingStairs(int[] cost) {
        int prev2 = 0, prev1 = 0;
        for (int i = 2; i <= cost.length; i++) {
            int curr = Math.min(prev1 + cost[i - 1], prev2 + cost[i - 2]);
            prev2 = prev1;
            prev1 = curr;
        }
        return prev1;
    }
}
```

---

### Complexity Analysis

- **Time Complexity:** $O(N)$ — Single linear pass.
- **Space Complexity:** $O(1)$ — Two rolling variables.

---

### Takeaway Pattern & Interview Traps

1. **The Top Is `len(cost)`, Not `len(cost) - 1`:** Stepping onto `len(cost) - 1` still requires paying `cost[-1]` to step past it to the top (`len(cost)`).
