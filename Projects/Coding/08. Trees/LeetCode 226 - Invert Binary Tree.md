---
date: "2026-11-27"
type: leetcode-solution
category: "Trees"
folder: "08. Trees"
title: "LeetCode 226: Invert Binary Tree"
tags:
  - leetcode
  - coding
  - trees
  - dfs
  - bfs
  - google
  - apple
---

# LeetCode 226: Invert Binary Tree

**Target Companies:** Google, Apple, Meta, Amazon  
**Difficulty:** Easy  
**Topic:** Preorder / Postorder Tree Structural Swap

---

### Problem Statement

Given the `root` of a binary tree, invert the tree, and return *its root*.

---

### Input & Output Formats & Constraints

- **Input:** `root: Optional[TreeNode]`
- **Output:** `Optional[TreeNode]`
- **Constraints:**
  - Number of nodes in $[0, 100]$.
  - $-100 \le \text{Node.val} \le 100$

---

### Key Idea & Intuition

Inverting a tree means mirroring it: at every node, swap its `left` and `right` child pointers, then recursively invert both subtrees.

---

### Solution Approach (Step-by-Step)

1. If `not root`: return `None`.
2. Swap `root.left, root.right = root.right, root.left`.
3. Recursively call `self.invertTree(root.left)` and `self.invertTree(root.right)`.
4. Return `root`.

---

### Visual Algorithm Walkthrough

```
     4                 4
   /   \             /   \
  2     7    -->    7     2
 / \   / \         / \   / \
1   3 6   9       9   6 3   1
```

---

### Solved Examples with Multiple Inputs

#### Example 1
- **Input:** `root = [4,2,7,1,3,6,9]`
- **Output:** `[4,7,2,9,6,3,1]`

#### Example 2
- **Input:** `root = []`
- **Output:** `[]`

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
    def invertTree(self, root: Optional[TreeNode]) -> Optional[TreeNode]:
        if not root:
            return None
        root.left, root.right = self.invertTree(root.right), self.invertTree(root.left)
        return root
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
    TreeNode* invertTree(TreeNode* root) {
        if (!root) return nullptr;
        std::swap(root->left, root->right);
        invertTree(root->left);
        invertTree(root->right);
        return root;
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
    public TreeNode invertTree(TreeNode root) {
        if (root == null) return null;
        TreeNode tmp = root.left;
        root.left = invertTree(root.right);
        root.right = invertTree(tmp);
        return root;
    }
}
```

---

### Complexity Analysis

- **Time Complexity:** $O(N)$ — Every node is visited once.
- **Space Complexity:** $O(H)$ — Recursion stack depth.

---

### Takeaway Pattern & Interview Traps

1. **Inorder Traversal Trap:** Swapping `left` and `right` *between* two inorder recursive calls (`invert(left); swap; invert(right)`) fails because `right` is actually the original `left`, inverting one subtree twice and leaving the other untouched! Always use Preorder or Postorder.
