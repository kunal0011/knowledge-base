---
date: "2026-12-03"
type: leetcode-solution
category: "Advanced Data Structures"
folder: "16. Advanced Data Structures"
title: "LeetCode 715: Range Module"
tags:
  - leetcode
  - coding
  - segment-tree
  - dynamic-segment-tree
  - google
---

# LeetCode 715: Range Module

**Target Companies:** Google, Meta, Bloomberg  
**Difficulty:** Hard  
**Topic:** Dynamic (Sparse) Segment Tree with Lazy Propagation / `TreeMap`

---

### Problem Statement

Design a data structure that tracks half-open intervals `[left, right)` of real numbers ($1 \le \text{left} < \text{right} \le 10^9$):
- `addRange(left, right)`: Adds `[left, right)`.
- `queryRange(left, right)`: Returns `True` if every real number in `[left, right)` is currently tracked.
- `removeRange(left, right)`: Stops tracking `[left, right)`.

---

### Key Idea & Intuition

Because coordinates go up to $10^9$ and operations arrive **online** (we don't know all endpoints in advance), we cannot preallocate a `4 * 10^9` array.
A **Dynamic Segment Tree** allocates child nodes **on demand** (`left_child`, `right_child`) only when an update or query descends into them!
- `node.covered`: boolean indicating whether the entire segment `[l, r]` is fully tracked.
- `node.lazy`: `None`, `True` (pending add), or `False` (pending remove).

---

### Implementations

#### Python 3 (Dynamic Lazy Segment Tree)
```python
class SegNode:
    __slots__ = ("left", "right", "covered", "lazy")

    def __init__(self, covered: bool = False):
        self.left = None
        self.right = None
        self.covered = covered
        self.lazy = None


class RangeModule:
    def __init__(self):
        self.root = SegNode(False)
        self.MAX_R = 10**9

    def _push(self, node: SegNode) -> None:
        if node.left is None:
            node.left = SegNode(node.covered)
        if node.right is None:
            node.right = SegNode(node.covered)
        if node.lazy is not None:
            node.left.covered = node.left.lazy = node.lazy
            node.right.covered = node.right.lazy = node.lazy
            node.lazy = None

    def _update(self, node: SegNode, l: int, r: int, ql: int, qr: int, val: bool) -> None:
        if ql <= l and r <= qr:
            node.covered = val
            node.lazy = val
            return
        self._push(node)
        mid = (l + r) // 2
        if ql <= mid:
            self._update(node.left, l, mid, ql, qr, val)
        if qr > mid:
            self._update(node.right, mid + 1, r, ql, qr, val)
        node.covered = node.left.covered and node.right.covered

    def _query(self, node: SegNode, l: int, r: int, ql: int, qr: int) -> bool:
        if ql <= l and r <= qr:
            return node.covered
        if node.lazy is not None:
            return node.lazy
        if node.left is None and node.right is None:
            return node.covered
        self._push(node)
        mid = (l + r) // 2
        res = True
        if ql <= mid:
            res = res and self._query(node.left, l, mid, ql, qr)
        if qr > mid and res:
            res = res and self._query(node.right, mid + 1, r, ql, qr)
        return res

    def addRange(self, left: int, right: int) -> None:
        self._update(self.root, 1, self.MAX_R, left, right - 1, True)

    def queryRange(self, left: int, right: int) -> bool:
        return self._query(self.root, 1, self.MAX_R, left, right - 1)

    def removeRange(self, left: int, right: int) -> None:
        self._update(self.root, 1, self.MAX_R, left, right - 1, False)
```

---

### Complexity
- **Time:** $O(\log(10^9)) \approx 30$ steps per operation.
- **Space:** $O(Q \log(10^9))$ nodes allocated lazily.
