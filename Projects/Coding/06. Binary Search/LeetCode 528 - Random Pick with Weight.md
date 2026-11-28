---
date: "2026-11-27"
type: leetcode-solution
category: "Binary Search"
folder: "06. Binary Search"
title: "LeetCode 528: Random Pick with Weight"
tags:
  - leetcode
  - coding
  - binary-search
  - prefix-sum
  - randomized
  - meta
  - google
---

# LeetCode 528: Random Pick with Weight

**Target Companies:** Meta (#1 Most Asked), Google, Uber, Amazon  
**Difficulty:** Medium  
**Topic:** Prefix Sums + Binary Search (Inverse CDF Sampling)

---

### Problem Statement

You are given a **0-indexed** array of positive integers `w` where `w[i]` describes the **weight** of the $i$-th index.

Implement `pickIndex()`, which **randomly** picks an index in the range `[0, w.length - 1]` and returns it. The **probability** of picking an index `i` is `w[i] / sum(w)`.

---

### Input & Output Formats & Constraints

- **Input:** `w: List[int]`
- **Output:** `int`
- **Constraints:**
  - $1 \le w.\text{length} \le 10^4$
  - $1 \le w[i] \le 10^5$
  - `pickIndex` will be called at most $10^4$ times.

---

### Key Idea & Intuition

Build a prefix sum array `prefix` where `prefix[i] = w[0] + ... + w[i]`, with `total = prefix[-1]`.
Each index `i` owns a contiguous interval of length `w[i]`: `(prefix[i-1], prefix[i]]`.
Generate a uniform random integer `target` in `[1, total]` and use binary search (`bisect_left`) to find the first index `i` where `prefix[i] >= target`.

---

### Solution Approach (Step-by-Step)

1. **Constructor:** Build `prefix` of cumulative sums.
2. **`pickIndex()`:**
   - Pick uniform random `target` in `[1, prefix[-1]]`.
   - Binary search `[0, len(prefix) - 1]` for the leftmost `mid` with `prefix[mid] >= target`.
   - Return `left`.

---

### Visual Algorithm Walkthrough

```
w = [1, 3, 2]
prefix = [1, 4, 6], total = 6
target in [1..6]:
  target = 1     -> index 0 (prob 1/6)
  target = 2,3,4 -> index 1 (prob 3/6)
  target = 5,6   -> index 2 (prob 2/6)
```

---

### Solved Examples with Multiple Inputs

#### Example 1
- **Input:** `w = [1, 3]`
- **Output:** Index `0` with probability `0.25`, index `1` with probability `0.75`.

---

### Multi-Language Implementations

#### 1. Python 3 (Clean, Typed)
```python
import bisect
import random
from typing import List

class Solution:
    def __init__(self, w: List[int]) -> None:
        self.prefix: List[int] = []
        running = 0
        for weight in w:
            running += weight
            self.prefix.append(running)

    def pickIndex(self) -> int:
        target = random.randint(1, self.prefix[-1])
        return bisect.bisect_left(self.prefix, target)
```

#### 2. C++ (C++17 / STL)
```cpp
#include <algorithm>
#include <random>
#include <vector>

class Solution {
    std::vector<int> prefix_;
    std::mt19937 rng_{std::random_device{}()};
public:
    Solution(const std::vector<int>& w) {
        prefix_.reserve(w.size());
        int sum = 0;
        for (int x : w) {
            sum += x;
            prefix_.push_back(sum);
        }
    }

    int pickIndex() {
        std::uniform_int_distribution<int> dist(1, prefix_.back());
        int target = dist(rng_);
        return static_cast<int>(
            std::lower_bound(prefix_.begin(), prefix_.end(), target) - prefix_.begin()
        );
    }
};
```

#### 3. Java (Modern, Typed)
```java
import java.util.Random;

class Solution {
    private final int[] prefix;
    private final Random rand = new Random();

    public Solution(int[] w) {
        prefix = new int[w.length];
        int sum = 0;
        for (int i = 0; i < w.length; i++) {
            sum += w[i];
            prefix[i] = sum;
        }
    }

    public int pickIndex() {
        int target = rand.nextInt(prefix[prefix.length - 1]) + 1;
        int left = 0, right = prefix.length - 1;
        while (left < right) {
            int mid = left + (right - left) / 2;
            if (prefix[mid] < target) left = mid + 1;
            else right = mid;
        }
        return left;
    }
}
```

---

### Complexity Analysis

- **Time Complexity:** $O(N)$ constructor, $O(\log N)$ per `pickIndex()`.
- **Space Complexity:** $O(N)$ for the prefix sum array.

---

### Takeaway Pattern & Interview Traps

1. **1-Indexed Random Range `[1, total]`:** Using `[0, total - 1]` with `prefix[mid] >= target` would give index `0` weight `w[0] + 1`! Using `[1, total]` with `lower_bound` (`>= target`) or `[0, total - 1]` with `upper_bound` (`> target`) keeps probabilities exact.
