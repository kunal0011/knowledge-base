---
date: "2026-11-27"
type: leetcode-solution
category: "Trees"
folder: "08. Trees"
title: "LeetCode 104: Maximum Depth of Binary Tree"
tags:
  - leetcode
  - coding
  - trees
  - dfs
  - bfs
  - google
  - amazon
---

# LeetCode 104: Maximum Depth of Binary Tree

**Target Companies:** Google, Amazon, LinkedIn, Meta  
**Difficulty:** Easy  
**Topic:** Bottom-Up Tree Recursion (DFS)

---

### Problem Statement

Given the `root` of a binary tree, return *its maximum depth*.

A binary tree's **maximum depth** is the number of nodes along the longest path from the root node down to the farthest leaf node.

---

### Input & Output Formats & Constraints

- **Input:** `root: Optional[TreeNode]`
- **Output:** `int`
- **Constraints:**
  - Number of nodes in $[0, 10^4]$.
  - $-100 \le \text{Node.val} \le 100$

---

### Key Idea & Intuition

The depth of an empty tree is `0`. For any non-empty node, its maximum depth is `1 + max(maxDepth(root.left), maxDepth(root.right))`.

---

### Solution Approach (Step-by-Step)

1. Base case: `if not root: return 0`.
2. Return `1 + max(self.maxDepth(root.left), self.maxDepth(root.right))`.

---

### Visual Algorithm Walkthrough

```
    3         depth = 1 + max(1, 2) = 3
   / \
  9  20       depth(9)=1, depth(20)=1+max(1,1)=2
    /  \
   15   7     depth(15)=1, depth(7)=1
```

---

### Solved Examples with Multiple Inputs

#### Example 1
- **Input:** `root = [3,9,20,null,null,15,7]`
- **Output:** `3`

#### Example 2
- **Input:** `root = []`
- **Output:** `0`

---

### Multi-Language Implementations

#### 1. Python 3 (Clean, Typed)
```python
from typing import Optional

class TreeNode:
    def __init__(self, val: int = 0, left: Optional['TreeNode'] = None, right: Optional['TreeNode'] = None):
        self.val = val
        self.left = left
        self.right = right

class Solution:
    def maxDepth(self, root: Optional[TreeNode]) -> int:
        if not root:
            return 0
        return 1 + max(self.maxDepth(root.left), self.maxDepth(root.right))
```

#### 2. C++ (C++17 / STL)
```cpp
#include <algorithm>

struct TreeNode {
    int val;
    TreeNode* left;
    TreeNode* right;
    TreeNode(int x = 0, TreeNode* l = nullptr, TreeNode* r = nullptr) : val(x), left(l), right(r) {}
};

class Solution {
public:
    int maxDepth(TreeNode* root) {
        if (!root) return 0;
        return 1 + std::max(maxDepth(root->left), maxDepth(root->right));
    }
};
```

#### 3. Java (Modern, Typed)
```java
class TreeNode {
    int val;
    TreeNode left, right;
    TreeNode(int val) { this.val = val; }
}

class Solution {
    public int maxDepth(TreeNode root) {
        if (root == null) return 0;
        return 1 + Math.max(maxDepth(root.left), maxDepth(root.right));
    }
}
```

---

### Complexity Analysis

- **Time Complexity:** $O(N)$ — Visits every node once.
- **Space Complexity:** $O(H)$ — Recursion stack height ($O(\log N)$ balanced, $O(N)$ skewed).

---

### Takeaway Pattern & Interview Traps

1. **Follow-up — Iterative BFS/DFS:** Be ready to write an iterative BFS (`levelOrder` counting levels) if asked to avoid recursion stack overflow on skewed trees of depth $10^4+$.
