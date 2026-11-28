---
date: "2026-11-27"
type: leetcode-solution
category: "Trees"
folder: "08. Trees"
title: "LeetCode 102: Binary Tree Level Order Traversal"
tags:
  - leetcode
  - coding
  - trees
  - bfs
  - queue
  - amazon
  - meta
---

# LeetCode 102: Binary Tree Level Order Traversal

**Target Companies:** Amazon (#1 Tree BFS), Meta, Google, Microsoft  
**Difficulty:** Medium  
**Topic:** Level-by-Level Breadth-First Search

---

### Problem Statement

Given the `root` of a binary tree, return *the level order traversal of its nodes' values* (i.e., from left to right, level by level).

---

### Input & Output Formats & Constraints

- **Input:** `root: Optional[TreeNode]`
- **Output:** `List[List[int]]`
- **Constraints:**
  - Number of nodes in $[0, 2000]$.
  - $-1000 \le \text{Node.val} \le 1000$

---

### Key Idea & Intuition

Use a FIFO queue initialized with `[root]`. At the start of each level, snapshot `level_size = len(queue)`. Pop exactly `level_size` nodes, record their values into `level`, and enqueue their non-null children for the next level.

---

### Solution Approach (Step-by-Step)

1. If `not root`: return `[]`.
2. Initialize `q = deque([root])`, `res = []`.
3. While `q`:
   - `level = []`
   - Repeat `len(q)` times:
     - `node = q.popleft()`, `level.append(node.val)`.
     - Enqueue `node.left` and `node.right` if present.
   - `res.append(level)`.
4. Return `res`.

---

### Visual Algorithm Walkthrough

```
      3
     / \
    9  20
      /  \
     15   7

Level 0 (size=1): [3]     -> enqueue 9, 20
Level 1 (size=2): [9, 20] -> enqueue 15, 7
Level 2 (size=2): [15, 7] -> done
Output: [[3], [9, 20], [15, 7]]
```

---

### Solved Examples with Multiple Inputs

#### Example 1
- **Input:** `root = [3,9,20,null,null,15,7]`
- **Output:** `[[3],[9,20],[15,7]]`

#### Example 2: Empty Tree
- **Input:** `root = []`
- **Output:** `[]`

---

### Multi-Language Implementations

#### 1. Python 3 (Clean, Typed)
```python
from collections import deque
from typing import List, Optional

class TreeNode:
    def __init__(self, val: int = 0, left: Optional['TreeNode'] = None, right: Optional['TreeNode'] = None):
        self.val = val
        self.left = left
        self.right = right

class Solution:
    def levelOrder(self, root: Optional[TreeNode]) -> List[List[int]]:
        if not root:
            return []
        res: List[List[int]] = []
        q: deque[TreeNode] = deque([root])
        while q:
            level: List[int] = []
            for _ in range(len(q)):
                node = q.popleft()
                level.append(node.val)
                if node.left:
                    q.append(node.left)
                if node.right:
                    q.append(node.right)
            res.append(level)
        return res
```

#### 2. C++ (C++17 / STL)
```cpp
#include <queue>
#include <vector>

struct TreeNode {
    int val;
    TreeNode* left;
    TreeNode* right;
    TreeNode(int x = 0, TreeNode* l = nullptr, TreeNode* r = nullptr) : val(x), left(l), right(r) {}
};

class Solution {
public:
    std::vector<std::vector<int>> levelOrder(TreeNode* root) {
        std::vector<std::vector<int>> res;
        if (!root) return res;
        std::queue<TreeNode*> q;
        q.push(root);
        while (!q.empty()) {
            int sz = static_cast<int>(q.size());
            std::vector<int> level;
            level.reserve(sz);
            for (int i = 0; i < sz; ++i) {
                TreeNode* node = q.front();
                q.pop();
                level.push_back(node->val);
                if (node->left) q.push(node->left);
                if (node->right) q.push(node->right);
            }
            res.push_back(std::move(level));
        }
        return res;
    }
};
```

#### 3. Java (Modern, Typed)
```java
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.List;
import java.util.Queue;

class TreeNode {
    int val;
    TreeNode left, right;
    TreeNode(int val) { this.val = val; }
}

class Solution {
    public List<List<Integer>> levelOrder(TreeNode root) {
        List<List<Integer>> res = new ArrayList<>();
        if (root == null) return res;
        Queue<TreeNode> q = new ArrayDeque<>();
        q.offer(root);
        while (!q.isEmpty()) {
            int sz = q.size();
            List<Integer> level = new ArrayList<>(sz);
            for (int i = 0; i < sz; i++) {
                TreeNode node = q.poll();
                level.add(node.val);
                if (node.left != null) q.offer(node.left);
                if (node.right != null) q.offer(node.right);
            }
            res.add(level);
        }
        return res;
    }
}
```

---

### Complexity Analysis

- **Time Complexity:** $O(N)$ — Every node is enqueued and dequeued once.
- **Space Complexity:** $O(N)$ — Queue holds at most $\lceil N/2 \rceil$ nodes at the bottom level.

---

### Takeaway Pattern & Interview Traps

1. **Snapshot `q.size()` Before the Inner Loop:** Evaluating `q.size()` dynamically inside the loop would mix adjacent levels together.
