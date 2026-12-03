---
date: "2026-12-03"
type: leetcode-solution
category: "Advanced Data Structures"
folder: "16. Advanced Data Structures"
title: "LeetCode 480: Sliding Window Median"
tags:
  - leetcode
  - coding
  - red-black-tree
  - two-heaps
  - sliding-window
  - google
  - meta
---

# LeetCode 480: Sliding Window Median

**Target Companies:** Google, Meta, Amazon, Bloomberg  
**Difficulty:** Hard  
**Topic:** Self-Balancing BST (Multiset / Order-Statistic Tree) / Two Heaps with Lazy Deletion

---

### Problem Statement

Given an array `nums` and an integer `k`, return the median of each sliding window of size `k` as it moves from left to right.

---

### Key Idea & Intuition

1. **BBST / `std::multiset` Approach:** Maintain a balanced BST of size $k$ with a pointer to the middle element(s), or use `SortedList` / Order-Statistic Tree for $O(\log k)$ insert, delete, and `k // 2`-th lookup.
2. **Two Heaps + Lazy Deletion (Standard Library Only):**
   - `small`: Max-Heap for the lower $\lceil k/2 \rceil$ elements.
   - `large`: Min-Heap for the upper $\lfloor k/2 \rfloor$ elements.
   - Track `delayed[val]` counts for elements that slid out of the window; pop them lazily only when they reach a heap top!
   - Maintain `balance` (actual active size difference between `small` and `large`) to rebalance in $O(\log N)$.

---

### Implementations

#### Python 3 (Two Heaps + Lazy Deletion)
```python
import heapq
from collections import defaultdict

class Solution:
    def medianSlidingWindow(self, nums: list[int], k: int) -> list[float]:
        small, large = [], []  # max-heap (-x), min-heap (x)
        delayed = defaultdict(int)
        small_size = large_size = 0

        def prune(heap, sign):
            while heap and delayed[sign * heap[0]] > 0:
                val = sign * heapq.heappop(heap)
                delayed[val] -= 1

        def rebalance():
            nonlocal small_size, large_size
            if small_size > large_size + 1:
                val = -heapq.heappop(small)
                small_size -= 1
                heapq.heappush(large, val)
                large_size += 1
                prune(small, -1)
            elif small_size < large_size:
                val = heapq.heappop(large)
                large_size -= 1
                heapq.heappush(small, -val)
                small_size += 1
                prune(large, 1)

        for i in range(k):
            heapq.heappush(small, -nums[i])
            small_size += 1
        for _ in range(k // 2):
            heapq.heappush(large, -heapq.heappop(small))
            small_size -= 1
            large_size += 1

        def get_median() -> float:
            return float(-small[0]) if k & 1 else (-small[0] + large[0]) / 2.0

        res = [get_median()]
        for i in range(k, len(nums)):
            in_num, out_num = nums[i], nums[i - k]
            if in_num <= -small[0]:
                heapq.heappush(small, -in_num)
                small_size += 1
            else:
                heapq.heappush(large, in_num)
                large_size += 1

            delayed[out_num] += 1
            if out_num <= -small[0]:
                small_size -= 1
                if out_num == -small[0]:
                    prune(small, -1)
            else:
                large_size -= 1
                if large and out_num == large[0]:
                    prune(large, 1)

            rebalance()
            res.append(get_median())
        return res
```

#### C++ (`std::multiset` — Red-Black Tree)
```cpp
class Solution {
public:
    vector<double> medianSlidingWindow(vector<int>& nums, int k) {
        multiset<int> window(nums.begin(), nums.begin() + k);
        auto mid = next(window.begin(), k / 2);
        vector<double> res;
        for (int i = k; ; ++i) {
            res.push_back((double(*mid) + *prev(mid, 1 - k % 2)) / 2.0);
            if (i == nums.size()) return res;
            window.insert(nums[i]);
            if (nums[i] < *mid) mid--;
            if (nums[i - k] <= *mid) mid++;
            window.erase(window.lower_bound(nums[i - k]));
        }
    }
};
```

#### Java (Two `TreeSet<Integer>` on Indices — $O(N \log k)$)
```java
class Solution {
    public double[] medianSlidingWindow(int[] nums, int k) {
        Comparator<Integer> cmp = (a, b) ->
            nums[a] != nums[b] ? Integer.compare(nums[a], nums[b]) : Integer.compare(a, b);
        TreeSet<Integer> left = new TreeSet<>(cmp.reversed()); // max-ordered lower half
        TreeSet<Integer> right = new TreeSet<>(cmp);           // min-ordered upper half

        Runnable rebalance = () -> {
            while (left.size() > right.size() + 1) right.add(left.pollFirst());
            while (left.size() < right.size()) left.add(right.pollFirst());
        };

        int n = nums.length;
        double[] res = new double[n - k + 1];
        for (int i = 0; i < n; i++) {
            if (left.isEmpty() || nums[i] <= nums[left.first()]) left.add(i);
            else right.add(i);
            rebalance.run();

            if (i >= k - 1) {
                res[i - k + 1] = (k % 2 == 1)
                    ? (double) nums[left.first()]
                    : ((double) nums[left.first()] + nums[right.first()]) / 2.0;
                int out = i - k + 1;
                if (!left.remove(out)) right.remove(out);
                rebalance.run();
            }
        }
        return res;
    }
}
```

---

### Complexity
- **Time:** $O(N \log N)$ (Two Heaps) / $O(N \log k)$ (`std::multiset` / Java `TreeSet`).
- **Space:** $O(N)$ / $O(k)$.
