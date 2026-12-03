---
date: "2026-12-03"
type: leetcode-solution
category: "Advanced Data Structures"
folder: "16. Advanced Data Structures"
title: "LeetCode 699: Falling Squares"
tags:
  - leetcode
  - coding
  - segment-tree
  - lazy-propagation
  - coordinate-compression
  - google
---

# LeetCode 699: Falling Squares

**Target Companies:** Google, Uber, Square  
**Difficulty:** Hard  
**Topic:** Coordinate Compression + Segment Tree with Lazy Propagation

---

### Problem Statement

Squares drop sequentially onto the X-axis. The $i$-th square has side length `positions[i][1]` and left edge `positions[i][0]` (covering `[left, left + side)`). Each square lands on top of the highest existing square overlapping its horizontal span, raising that span's height to `base_height + side`. Return an array `ans` where `ans[i]` is the tallest height across the entire X-axis after the $i$-th square drops.

---

### Constraints
- $1 \le \text{positions.length} \le 1000$
- $1 \le \text{left}_i \le 10^8$, $1 \le \text{side}_i \le 10^6$

---

### Key Idea & Intuition

1. **Coordinate Compression:** Coordinates reach $10^8$, but there are only $\le 2000$ endpoints (`left` and `left + side`). Notice intervals are **half-open** `[l, r)` so touching edges (`[1, 3)` and `[3, 5)`) do **not** overlap! Mapping endpoints to indices `0..M-1`, a square covers leaf indices `[L_idx, R_idx - 1]`.
2. **Lazy Segment Tree (Range Max Query + Range Assign):**
   - Query the maximum height `base = query(L_idx, R_idx - 1)`.
   - Set the entire range `[L_idx, R_idx - 1]` to `new_h = base + side` using lazy assignment (`lazy[node] = new_h`).
   - Track global `max_h = max(max_h, new_h)`.

---

### Implementations

#### Python 3
```python
class Solution:
    def fallingSquares(self, positions: list[list[int]]) -> list[int]:
        coords = sorted({p[0] for p in positions} | {p[0] + p[1] for p in positions})
        idx = {x: i for i, x in enumerate(coords)}
        n = len(coords) - 1
        tree = [0] * (4 * n)
        lazy = [0] * (4 * n)

        def push(node: int) -> None:
            if lazy[node]:
                tree[2 * node] = lazy[2 * node] = lazy[node]
                tree[2 * node + 1] = lazy[2 * node + 1] = lazy[node]
                lazy[node] = 0

        def query(node: int, l: int, r: int, ql: int, qr: int) -> int:
            if ql <= l and r <= qr:
                return tree[node]
            push(node)
            mid = (l + r) // 2
            res = 0
            if ql <= mid:
                res = max(res, query(2 * node, l, mid, ql, qr))
            if qr > mid:
                res = max(res, query(2 * node + 1, mid + 1, r, ql, qr))
            return res

        def update(node: int, l: int, r: int, ql: int, qr: int, val: int) -> None:
            if ql <= l and r <= qr:
                tree[node] = lazy[node] = val
                return
            push(node)
            mid = (l + r) // 2
            if ql <= mid:
                update(2 * node, l, mid, ql, qr, val)
            if qr > mid:
                update(2 * node + 1, mid + 1, r, ql, qr, val)
            tree[node] = max(tree[2 * node], tree[2 * node + 1])

        ans, global_max = [], 0
        for left, side in positions:
            ql, qr = idx[left], idx[left + side] - 1
            new_h = query(1, 0, n - 1, ql, qr) + side
            update(1, 0, n - 1, ql, qr, new_h)
            global_max = max(global_max, new_h)
            ans.append(global_max)
        return ans
```

#### C++ (Coordinate Compression + Lazy Segment Tree)
```cpp
class Solution {
    vector<int> tree, lazy;

    void push(int node) {
        if (lazy[node]) {
            tree[2 * node] = lazy[2 * node] = lazy[node];
            tree[2 * node + 1] = lazy[2 * node + 1] = lazy[node];
            lazy[node] = 0;
        }
    }

    int query(int node, int l, int r, int ql, int qr) {
        if (ql <= l && r <= qr) return tree[node];
        push(node);
        int mid = l + (r - l) / 2, res = 0;
        if (ql <= mid) res = max(res, query(2 * node, l, mid, ql, qr));
        if (qr > mid) res = max(res, query(2 * node + 1, mid + 1, r, ql, qr));
        return res;
    }

    void update(int node, int l, int r, int ql, int qr, int val) {
        if (ql <= l && r <= qr) {
            tree[node] = lazy[node] = val;
            return;
        }
        push(node);
        int mid = l + (r - l) / 2;
        if (ql <= mid) update(2 * node, l, mid, ql, qr, val);
        if (qr > mid) update(2 * node + 1, mid + 1, r, ql, qr, val);
        tree[node] = max(tree[2 * node], tree[2 * node + 1]);
    }

public:
    vector<int> fallingSquares(vector<vector<int>>& positions) {
        vector<int> coords;
        for (const auto& p : positions) {
            coords.push_back(p[0]);
            coords.push_back(p[0] + p[1]);
        }
        sort(coords.begin(), coords.end());
        coords.erase(unique(coords.begin(), coords.end()), coords.end());

        int n = (int)coords.size() - 1;
        tree.assign(4 * n, 0);
        lazy.assign(4 * n, 0);

        vector<int> ans;
        int globalMax = 0;
        for (const auto& p : positions) {
            int ql = (int)(lower_bound(coords.begin(), coords.end(), p[0]) - coords.begin());
            int qr = (int)(lower_bound(coords.begin(), coords.end(), p[0] + p[1]) - coords.begin()) - 1;
            int newH = query(1, 0, n - 1, ql, qr) + p[1];
            update(1, 0, n - 1, ql, qr, newH);
            globalMax = max(globalMax, newH);
            ans.push_back(globalMax);
        }
        return ans;
    }
};
```

#### Java (Coordinate Compression + Lazy Segment Tree)
```java
class Solution {
    private int[] tree, lazy;

    private void push(int node) {
        if (lazy[node] != 0) {
            tree[2 * node] = lazy[2 * node] = lazy[node];
            tree[2 * node + 1] = lazy[2 * node + 1] = lazy[node];
            lazy[node] = 0;
        }
    }

    private int query(int node, int l, int r, int ql, int qr) {
        if (ql <= l && r <= qr) return tree[node];
        push(node);
        int mid = l + (r - l) / 2, res = 0;
        if (ql <= mid) res = Math.max(res, query(2 * node, l, mid, ql, qr));
        if (qr > mid) res = Math.max(res, query(2 * node + 1, mid + 1, r, ql, qr));
        return res;
    }

    private void update(int node, int l, int r, int ql, int qr, int val) {
        if (ql <= l && r <= qr) {
            tree[node] = lazy[node] = val;
            return;
        }
        push(node);
        int mid = l + (r - l) / 2;
        if (ql <= mid) update(2 * node, l, mid, ql, qr, val);
        if (qr > mid) update(2 * node + 1, mid + 1, r, ql, qr, val);
        tree[node] = Math.max(tree[2 * node], tree[2 * node + 1]);
    }

    public List<Integer> fallingSquares(int[][] positions) {
        TreeSet<Integer> set = new TreeSet<>();
        for (int[] p : positions) {
            set.add(p[0]);
            set.add(p[0] + p[1]);
        }
        Map<Integer, Integer> idx = new HashMap<>();
        int m = 0;
        for (int c : set) idx.put(c, m++);

        int n = m - 1;
        tree = new int[4 * n];
        lazy = new int[4 * n];

        List<Integer> ans = new ArrayList<>();
        int globalMax = 0;
        for (int[] p : positions) {
            int ql = idx.get(p[0]), qr = idx.get(p[0] + p[1]) - 1;
            int newH = query(1, 0, n - 1, ql, qr) + p[1];
            update(1, 0, n - 1, ql, qr, newH);
            globalMax = Math.max(globalMax, newH);
            ans.add(globalMax);
        }
        return ans;
    }
}
```

---

### Complexity & Traps
- **Time:** $O(N \log N)$ where $N = \text{len(positions)}$.
- **Space:** $O(N)$.
- **Trap:** Using closed `[idx[left], idx[right]]` instead of `[idx[left], idx[right] - 1]` causes adjacent non-overlapping squares (`[1, 3)` and `[3, 5)`) to stack on top of each other!
