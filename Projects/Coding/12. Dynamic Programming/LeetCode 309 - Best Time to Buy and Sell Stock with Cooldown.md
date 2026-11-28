---
date: "2026-11-27"
type: leetcode-solution
category: "Dynamic Programming"
folder: "12. Dynamic Programming"
title: "LeetCode 309: Best Time to Buy and Sell Stock with Cooldown"
tags:
  - leetcode
  - coding
  - dynamic-programming
  - state-machine
  - google
  - amazon
---

# LeetCode 309: Best Time to Buy and Sell Stock with Cooldown

**Target Companies:** Google, Amazon, Meta, Apple  
**Difficulty:** Medium  
**Topic:** Finite State Machine DP ($O(1)$ Space)

---

### Problem Statement

You are given an array `prices` where `prices[i]` is the price of a given stock on the $i$-th day.

Find the maximum profit you can achieve. You may complete as many transactions as you like (buy one and sell one share of the stock multiple times) with the following restriction:
- After you sell your stock, you cannot buy stock on the next day (i.e., **cooldown one day**).

---

### Input & Output Formats & Constraints

- **Input:** `prices: List[int]`
- **Output:** `int`
- **Constraints:**
  - $1 \le \text{prices.length} \le 5000$
  - $0 \le \text{prices}[i] \le 1000$

---

### Key Idea & Intuition

At the end of day $i$, you are in one of **three states**:
1. `hold`: currently holding a stock (`max(hold, rest - price)`).
2. `sold`: just sold a stock today (`hold + price`).
3. `rest`: not holding, and not in cooldown from selling today (`max(rest, sold)`).

---

### Solution Approach (Step-by-Step)

1. Initialize `hold = -prices[0]`, `sold = 0`, `rest = 0`.
2. For each `p` in `prices[1:]`:
   - `prev_sold = sold`
   - `sold = hold + p`
   - `hold = max(hold, rest - p)`
   - `rest = max(rest, prev_sold)`
3. Return `max(sold, rest)`.

---

### Visual Algorithm Walkthrough

```
prices = [1, 2, 3, 0, 2]
Day 0 (p=1): hold=-1, sold=0, rest=0
Day 1 (p=2): sold=1,  hold=-1, rest=0
Day 2 (p=3): sold=2,  hold=-1, rest=1
Day 3 (p=0): sold=-1, hold=1,  rest=2  (buy at 0 using rest=2 -> hold=2? Wait: rest=1 -> hold=max(-1, 1-0)=1!)
Day 4 (p=2): sold=3,  hold=1,  rest=2
Max(sold, rest) = 3!
```

---

### Solved Examples with Multiple Inputs

#### Example 1
- **Input:** `prices = [1,2,3,0,2]`
- **Output:** `3` (`[buy, sell, cooldown, buy, sell]`)

#### Example 2
- **Input:** `prices = [1]`
- **Output:** `0`

---

### Multi-Language Implementations

#### 1. Python 3 (Clean, Typed)
```python
from typing import List

class Solution:
    def maxProfit(self, prices: List[int]) -> int:
        hold = -prices[0]
        sold = 0
        rest = 0
        for p in prices[1:]:
            prev_sold = sold
            sold = hold + p
            hold = max(hold, rest - p)
            rest = max(rest, prev_sold)
        return max(sold, rest)
```

#### 2. C++ (C++17 / STL)
```cpp
#include <algorithm>
#include <vector>

class Solution {
public:
    int maxProfit(const std::vector<int>& prices) {
        int hold = -prices[0], sold = 0, rest = 0;
        for (size_t i = 1; i < prices.size(); ++i) {
            int prevSold = sold;
            sold = hold + prices[i];
            hold = std::max(hold, rest - prices[i]);
            rest = std::max(rest, prevSold);
        }
        return std::max(sold, rest);
    }
};
```

#### 3. Java (Modern, Typed)
```java
class Solution {
    public int maxProfit(int[] prices) {
        int hold = -prices[0], sold = 0, rest = 0;
        for (int i = 1; i < prices.length; i++) {
            int prevSold = sold;
            sold = hold + prices[i];
            hold = Math.max(hold, rest - prices[i]);
            rest = Math.max(rest, prevSold);
        }
        return Math.max(sold, rest);
    }
}
```

---

### Complexity Analysis

- **Time Complexity:** $O(N)$ — Single pass.
- **Space Complexity:** $O(1)$ — Three state variables.

---

### Takeaway Pattern & Interview Traps

1. **State Machine Generalization:** This 3-state transition model cleanly extends to transaction fees (`LC 714`) and at-most-$K$ transactions (`LC 188`).
