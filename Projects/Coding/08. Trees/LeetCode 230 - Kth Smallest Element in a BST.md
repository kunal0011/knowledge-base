---
date: "2026-11-27"
type: leetcode-solution
category: "Trees"
folder: "08. Trees"
title: "LeetCode 230: Kth Smallest Element in a BST"
tags:
  - leetcode
  - coding
  - trees
  - bst
  - inorder-traversal
  - amazon
  - google
---

# LeetCode 230: Kth Smallest Element in a BST

**Target Companies:** Amazon, Google, Meta, Uber  
**Difficulty:** Medium  
**Topic:** Iterative Inorder BST Traversal

---

### Problem Statement

Given the `root` of a binary search tree, and an integer `k`, return *the `k`-th smallest value (**1-indexed**) of all the values of the nodes in the tree*.

---

### Input & Output Formats & Constraints

- **Input:** `root: Optional[TreeNode]`, `k: int`
- **Output:** `int`
- **Constraints:**
  - $1 \le k \le n \le 10^4$
  - $0 \le \text{Node.val} \le 10^4$

---

### Key Idea & Intuition

An **inorder traversal** (`Left -> Node -> Right`) of a Binary Search Tree visits nodes in strictly ascending order!
Using an **iterative stack** lets us stop immediately upon visiting the `k`-th node without traversing the rest of the tree.

---

### Solution Approach (Step-by-Step)

1. Initialize `stack = []`, `curr = root`.
2. While `curr or stack`:
   - Push all left descendants: `while curr: stack.append(curr); curr = curr.left`.
   - Pop `curr = stack.pop()`, decrement `k -= 1`.
   - If `k == 0`: return `curr.val`.
   - Move right: `curr = curr.right`.

---

### Visual Algorithm Walkthrough

```
    3
   / \
  1   4      k = 2
   \
    2

Push 3, 1 -> pop 1 (k=1) -> go right to 2 -> push 2 -> pop 2 (k=0) -> return 2!
```

---

### Solved Examples with Multiple Inputs

#### Example 1
- **Input:** `root = [3,1,4,null,2], k = 1`
- **Output:** `1`

#### Example 2
- **Input:** `root = [5,3,6,2,4,null,null,1], k = 3`
- **Output:** `3`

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
    def kthSmallest(self, root: Optional[TreeNode], k: int) -> int:
        stack: list[TreeNode] = []
        curr = root
        while curr or stack:
            while curr:
                stack.append(curr)
                curr = curr.left
            curr = stack.pop()
            k -= 1
            if k == 0:
                return curr.val
            curr = curr.right
        return -1
```

#### 2. C++ (C++17 / STL)
```cpp
#include <stack>

struct TreeNode {
    int val;
    TreeNode* left;
    TreeNode* right;
    TreeNode(int x = 0, TreeNode* l = nullptr, TreeNode* r = nullptr) : val(x), left(l), right(r) {}
};

class Solution {
public:
    int kthSmallest(TreeNode* root, int k) {
        std::stack<TreeNode*> st;
        TreeNode* curr = root;
        while (curr || !st.empty()) {
            while (curr) {
                st.push(curr);
                curr = curr->left;
            }
            curr = st.top();
            st.pop();
            if (--k == 0) return curr->val;
            curr = curr->right;
        }
        return -1;
    }
};
```

#### 3. Java (Modern, Typed)
```java
import java.util.ArrayDeque;
import java.util.Deque;

class TreeNode {
    int val;
    TreeNode left, right;
    TreeNode(int val) { this.val = val; }
}

class Solution {
    public int kthSmallest(TreeNode root, int k) {
        Deque<TreeNode> stack = new ArrayDeque<>();
        TreeNode curr = root;
        while (curr != null || !stack.isEmpty()) {
            while (curr != null) {
                stack.push(curr);
                curr = curr.left;
            }
            curr = stack.pop();
            if (--k == 0) return curr.val;
            curr = curr.right;
        }
        return -1;
    }
}
```

---

### Complexity Analysis

- **Time Complexity:** $O(H + k)$ — Descends $H$ to the minimum, then visits $k$ nodes.
- **Space Complexity:** $O(H)$ — Stack holds at most $H$ ancestors.

---

### Takeaway Pattern & Interview Traps

1. **Follow-up (Frequent Inserts/Deletes):** If the BST is modified often, augment each node with `subtree_size` (Order-Statistic Tree) to answer `kthSmallest` in $O(H)$ time.
