---
date: "2026-12-03"
type: leetcode-solution
category: "Advanced Data Structures"
folder: "16. Advanced Data Structures"
title: "LeetCode 307: Range Sum Query - Mutable"
tags:
  - leetcode
  - coding
  - fenwick-tree
  - segment-tree
  - google
  - amazon
---

# LeetCode 307: Range Sum Query - Mutable

**Target Companies:** Google, Amazon, Meta, Bloomberg  
**Difficulty:** Medium  
**Topic:** Fenwick Tree (Binary Indexed Tree) / Segment Tree

---

### Problem Statement

Given an integer array `nums`, handle multiple queries of the following types:
1. **Update** the value of an element in `nums` at index `index` to `val`.
2. **Calculate** the sum of the elements of `nums` between indices `left` and `right` inclusive (`nums[left] + nums[left + 1] + ... + nums[right]`).

---

### Input & Output Formats & Constraints

- **Input:** `nums: List[int]`, followed by `update(index, val)` and `sumRange(left, right)` calls.
- **Constraints:**
  - $1 \le \text{nums.length} \le 3 \times 10^4$
  - $-100 \le \text{nums}[i] \le 100$
  - At most $3 \times 10^4$ calls to `update` and `sumRange`.

---

### Key Idea & Intuition

- **Why Prefix Sums Fail:** A static prefix sum array gives $O(1)$ queries but $O(N)$ updates, resulting in $O(Q \cdot N)$ total time (TLE).
- **Fenwick Tree (BIT):** Stores partial prefix sums in power-of-two blocks (`i & -i`). Updating `nums[index]` computes `delta = val - nums[index]` and propagates `delta` up `O(\log N)` parent blocks. `sumRange(l, r)` is `prefix(r) - prefix(l - 1)` in `O(\log N)`.
- **Alternative (Iterative Segment Tree):** Uses a $2N$ array with $O(N)$ build and $O(\log N)$ point update / range sum.

---

### Implementations

#### Python 3 (Fenwick Tree)
```python
class NumArray:
    def __init__(self, nums: list[int]):
        self.n = len(nums)
        self.nums = nums[:]
        self.bit = [0] * (self.n + 1)
        for i, v in enumerate(nums, 1):
            self.bit[i] += v
            j = i + (i & -i)
            if j <= self.n:
                self.bit[j] += self.bit[i]

    def update(self, index: int, val: int) -> None:
        delta = val - self.nums[index]
        self.nums[index] = val
        i = index + 1
        while i <= self.n:
            self.bit[i] += delta
            i += i & -i

    def _prefix(self, idx: int) -> int:
        i, s = idx + 1, 0
        while i > 0:
            s += self.bit[i]
            i -= i & -i
        return s

    def sumRange(self, left: int, right: int) -> int:
        return self._prefix(right) - (self._prefix(left - 1) if left > 0 else 0)
```

#### C++
```cpp
class NumArray {
    int n;
    vector<int> nums, bit;
    int prefix(int idx) {
        int s = 0;
        for (int i = idx + 1; i > 0; i -= i & -i) s += bit[i];
        return s;
    }
public:
    NumArray(vector<int>& nums) : n(nums.size()), nums(nums), bit(n + 1, 0) {
        for (int i = 1; i <= n; ++i) {
            bit[i] += nums[i - 1];
            int j = i + (i & -i);
            if (j <= n) bit[j] += bit[i];
        }
    }
    void update(int index, int val) {
        int delta = val - nums[index];
        nums[index] = val;
        for (int i = index + 1; i <= n; i += i & -i) bit[i] += delta;
    }
    int sumRange(int left, int right) {
        return prefix(right) - (left > 0 ? prefix(left - 1) : 0);
    }
};
```

#### Java
```java
class NumArray {
    private int n;
    private int[] nums, bit;

    public NumArray(int[] nums) {
        this.n = nums.length;
        this.nums = nums.clone();
        this.bit = new int[n + 1];
        for (int i = 1; i <= n; i++) {
            bit[i] += nums[i - 1];
            int j = i + (i & -i);
            if (j <= n) bit[j] += bit[i];
        }
    }

    public void update(int index, int val) {
        int delta = val - nums[index];
        nums[index] = val;
        for (int i = index + 1; i <= n; i += i & -i) bit[i] += delta;
    }

    private int prefix(int idx) {
        int s = 0;
        for (int i = idx + 1; i > 0; i -= i & -i) s += bit[i];
        return s;
    }

    public int sumRange(int left, int right) {
        return prefix(right) - (left > 0 ? prefix(left - 1) : 0);
    }
}
```

---

### Complexity & Interview Traps
- **Time:** $O(N)$ build; $O(\log N)$ per `update` and `sumRange`.
- **Space:** $O(N)$.
- **Trap:** `update(index, val)` **sets** `nums[index] = val` (not adds `val`), so always pass `delta = val - self.nums[index]` to the BIT!
