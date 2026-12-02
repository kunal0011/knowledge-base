---
date: "2026-12-03"
type: leetcode-solution
category: "Advanced Data Structures"
folder: "16. Advanced Data Structures"
title: "LeetCode 315: Count of Smaller Numbers After Self"
tags:
  - leetcode
  - coding
  - fenwick-tree
  - coordinate-compression
  - google
  - amazon
---

# LeetCode 315: Count of Smaller Numbers After Self

**Target Companies:** Google, Amazon, Meta, Microsoft  
**Difficulty:** Hard  
**Topic:** Coordinate Compression + Fenwick Tree (BIT) / Merge Sort

---

### Problem Statement

Given an integer array `nums`, return an integer array `counts` where `counts[i]` is the number of smaller elements to the right of `nums[i]`.

---

### Constraints
- $1 \le \text{nums.length} \le 10^5$
- $-10^4 \le \text{nums}[i] \le 10^4$

---

### Key Idea & Intuition

1. **Coordinate Compression:** Map unique sorted values in `nums` to 1-based ranks `1 .. U` (`rank[v]`). This works even if values reach $\pm 10^9$.
2. **Right-to-Left BIT Sweep:** Iterate `nums` from right to left (`i = n - 1` down to `0`).
   - Query `bit.prefix(rank[nums[i]] - 1)` to count how many *already-seen* elements (all to the right of `i`) have a strictly smaller rank.
   - Insert `nums[i]` into the BIT via `bit.add(rank[nums[i]], 1)`.

---

### Implementations

#### Python 3
```python
class Solution:
    def countSmaller(self, nums: list[int]) -> list[int]:
        sorted_unique = sorted(set(nums))
        rank = {v: i + 1 for i, v in enumerate(sorted_unique)}
        m = len(sorted_unique)
        bit = [0] * (m + 1)

        def add(i: int, delta: int) -> None:
            while i <= m:
                bit[i] += delta
                i += i & -i

        def query(i: int) -> int:
            s = 0
            while i > 0:
                s += bit[i]
                i -= i & -i
            return s

        ans = [0] * len(nums)
        for i in range(len(nums) - 1, -1, -1):
            r = rank[nums[i]]
            ans[i] = query(r - 1)
            add(r, 1)
        return ans
```

#### C++
```cpp
class Solution {
public:
    vector<int> countSmaller(vector<int>& nums) {
        vector<int> vals = nums;
        sort(vals.begin(), vals.end());
        vals.erase(unique(vals.begin(), vals.end()), vals.end());
        int m = vals.size();
        vector<int> bit(m + 1, 0), ans(nums.size(), 0);

        auto add = [&](int i) {
            for (; i <= m; i += i & -i) bit[i]++;
        };
        auto query = [&](int i) {
            int s = 0;
            for (; i > 0; i -= i & -i) s += bit[i];
            return s;
        };

        for (int i = (int)nums.size() - 1; i >= 0; --i) {
            int r = (lower_bound(vals.begin(), vals.end(), nums[i]) - vals.begin()) + 1;
            ans[i] = query(r - 1);
            add(r);
        }
        return ans;
    }
};
```

#### Java
```java
class Solution {
    public List<Integer> countSmaller(int[] nums) {
        int[] sorted = Arrays.stream(nums).distinct().sorted().toArray();
        int m = sorted.length;
        int[] bit = new int[m + 1];
        Integer[] ans = new Integer[nums.length];

        for (int i = nums.length - 1; i >= 0; i--) {
            int r = Arrays.binarySearch(sorted, nums[i]) + 1;
            int s = 0;
            for (int idx = r - 1; idx > 0; idx -= idx & -idx) s += bit[idx];
            ans[i] = s;
            for (int idx = r; idx <= m; idx += idx & -idx) bit[idx]++;
        }
        return Arrays.asList(ans);
    }
}
```

---

### Complexity
- **Time:** $O(N \log N)$ (sorting for compression + $N$ BIT operations).
- **Space:** $O(N)$.
