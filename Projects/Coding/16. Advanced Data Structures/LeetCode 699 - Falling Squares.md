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

---

### Complexity & Traps
- **Time:** $O(N \log N)$ where $N = \text{len(positions)}$.
- **Space:** $O(N)$.
- **Trap:** Using closed `[idx[left], idx[right]]` instead of `[idx[left], idx[right] - 1]` causes adjacent non-overlapping squares (`[1, 3)` and `[3, 5)`) to stack on top of each other!
