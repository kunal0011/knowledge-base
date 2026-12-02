# Chapter 08: Trees — Pattern Guide

> **Navigation:** [← Linked List](../07.%20Linked%20List/pattern.md) | [Coding Home](../README.md) | [Masterclass Index](../Coding%20-%20LeetCode%20Masterclass%20Index.md) | [Next: Heap & Priority Queue →](../09.%20Heap%20%26%20Priority%20Queue/pattern.md)

---

## 1. Core Intuition & When to Reach for This Chapter

Trees are acyclic connected graphs with a natural **recursive substructure**: every subtree is itself a smaller tree. Most tree problems fall into **Bottom-Up Postorder DFS** (children return values to parent), **Top-Down Preorder DFS** (parent passes state/bounds to children), **Level-Order BFS**, **BST Inorder Monotonicity**, or **Trie Prefix Trees**.

---

## 2. Pattern Ideation & Decision Flowchart

```mermaid
flowchart TD
    A["Tree Problem"] --> B{"Need level-by-level,<br/>right view, or distance K?"}
    B -- "Yes" --> P1["Pattern 1: BFS Level-Order & Graph Conversion"]
    A --> C{"Computes height, diameter,<br/>max path sum, or LCA?"}
    C -- "Yes (Bottom-Up)" --> P2["Pattern 2: Postorder DFS (Subtree Return + Global Ans)"]
    A --> D{"Passes path/range down,<br/>constructs, or serializes?"}
    D -- "Yes (Top-Down)" --> P3["Pattern 3: Preorder DFS, Construction & Serialization"]
    A --> E{"Binary Search Tree (BST)<br/>or Catalan counting?"}
    E -- "Yes" --> P4["Pattern 4: BST Inorder Monotonicity & Properties"]
    A --> F{"Prefix string lookup<br/>or wildcard search?"}
    F -- "Yes" --> P5["Pattern 5: Trie (Prefix Tree)"]
```

---

## 3. Sub-Patterns, Templates & Chapter Problems

### Pattern 1: BFS Level-Order & Tree-as-Graph Traversal
- **Core Idea:** Process one depth level at a time (`for _ in range(len(q)):`). For problems requiring upward traversal (like *Nodes Distance K*), build a `parent` map via DFS first, then run undirected BFS.
- **Problems:**
  - [LeetCode 102 - Binary Tree Level Order Traversal](./LeetCode%20102%20-%20Binary%20Tree%20Level%20Order%20Traversal.md) *(Medium)* — Classic queue-sized level grouping.
  - [LeetCode 199 - Binary Tree Right Side View](./LeetCode%20199%20-%20Binary%20Tree%20Right%20Side%20View.md) *(Medium)* — Last node of each BFS level (or right-first DFS).
  - [LeetCode 993 - Cousins in Binary Tree](./LeetCode%20993%20-%20Cousins%20in%20Binary%20Tree.md) *(Easy)* — Same BFS level, different parents.
  - [LeetCode 987 - Vertical Order Traversal of a Binary Tree](./LeetCode%20987%20-%20Vertical%20Order%20Traversal%20of%20a%20Binary%20Tree.md) *(Hard)* — `(col, row, val)` coordinate sorting.
  - [LeetCode 863 - All Nodes Distance K in Binary Tree](./LeetCode%20863%20-%20All%20Nodes%20Distance%20K%20in%20Binary%20Tree.md) *(Medium)* — Parent pointers + multi-directional BFS.
  - [LeetCode 1377 - Frog Position After T Seconds](./LeetCode%201377%20-%20Frog%20Position%20After%20T%20Seconds.md) *(Hard)* — Tree BFS/DFS probability propagation.

### Pattern 2: Bottom-Up Postorder DFS (Subtree Contribution & LCA)
- **Core Idea:** Solve left and right subtrees first, then **return** a single-branch metric to the parent while updating a **global** variable with the combined (inverted-V) path through the current node.
- **Template:**
  ```python
  def dfs(node):
      if not node: return 0
      l, r = max(0, dfs(node.left)), max(0, dfs(node.right))
      self.ans = max(self.ans, node.val + l + r)  # combined path
      return node.val + max(l, r)                 # single-branch return
  ```
- **Problems:**
  - [LeetCode 104 - Maximum Depth of Binary Tree](./LeetCode%20104%20-%20Maximum%20Depth%20of%20Binary%20Tree.md) *(Easy)* — `1 + max(left, right)`.
  - [LeetCode 543 - Diameter of Binary Tree](./LeetCode%20543%20-%20Diameter%20of%20Binary%20Tree.md) *(Easy)* — Global `max(l + r)`, return `1 + max(l, r)`.
  - [LeetCode 124 - Binary Tree Maximum Path Sum](./LeetCode%20124%20-%20Binary%20Tree%20Maximum%20Path%20Sum.md) *(Hard)* — Clamp negative branches to `0`, update global inverted-V sum.
  - [LeetCode 236 - Lowest Common Ancestor of a Binary Tree](./LeetCode%20236%20-%20Lowest%20Common%20Ancestor%20of%20a%20Binary%20Tree.md) *(Medium)* — Return node if `p` or `q` found; if both sides non-null, current is LCA.
  - [LeetCode 1372 - Longest ZigZag Path in a Binary Tree](./LeetCode%201372%20-%20Longest%20ZigZag%20Path%20in%20a%20Binary%20Tree.md) *(Medium)* — Tree DP tracking `(left_len, right_len)`.

### Pattern 3: Top-Down Preorder DFS, Construction & Serialization
- **Core Idea:** Pass accumulated path state downward (`curr = curr * 10 + node.val`), swap children in-place, flatten via reverse-postorder/Morris, or reconstruct from `preorder + inorder` using a hash map of inorder indices.
- **Problems:**
  - [LeetCode 129 - Sum Root to Leaf Numbers](./LeetCode%20129%20-%20Sum%20Root%20to%20Leaf%20Numbers.md) *(Medium)* — Base-10 accumulation down to leaves.
  - [LeetCode 1022 - Sum of Root To Leaf Binary Numbers](./LeetCode%201022%20-%20Sum%20of%20Root%20To%20Leaf%20Binary%20Numbers.md) *(Easy)* — Bitwise `(curr << 1) | node.val` accumulation.
  - [LeetCode 226 - Invert Binary Tree](./LeetCode%20226%20-%20Invert%20Binary%20Tree.md) *(Easy)* — Swap `left, right` recursively.
  - [LeetCode 114 - Flatten Binary Tree to Linked List](./LeetCode%20114%20-%20Flatten%20Binary%20Tree%20to%20Linked%20List.md) *(Medium)* — Reverse postorder (`right -> left -> root`) or Morris $O(1)$ rewiring.
  - [LeetCode 105 - Construct Binary Tree from Preorder and Inorder Traversal](./LeetCode%20105%20-%20Construct%20Binary%20Tree%20from%20Preorder%20and%20Inorder%20Traversal.md) *(Medium)* — Root from preorder + `inorder` index split map.
  - [LeetCode 297 - Serialize and Deserialize Binary Tree](./LeetCode%20297%20-%20Serialize%20and%20Deserialize%20Binary%20Tree.md) *(Hard)* — Preorder with `#` null sentinels (or BFS).
  - [LeetCode 222 - Count Complete Tree Nodes](./LeetCode%20222%20-%20Count%20Complete%20Tree%20Nodes.md) *(Easy / Medium)* — Compare leftmost & rightmost heights for $O(\log^2 N)$ count.

### Pattern 4: Binary Search Tree (BST) Inorder & Properties
- **Core Idea:** An **inorder traversal** of a valid BST visits values in **strictly increasing order**. Use `(low, high)` bounds for validation, inorder traversal for Kth smallest / swapped-node recovery, or value comparison for $O(H)$ LCA.
- **Problems:**
  - [LeetCode 98 - Validate Binary Search Tree](./LeetCode%2098%20-%20Validate%20Binary%20Search%20Tree.md) *(Medium)* — `(low, high)` interval bounds or inorder check.
  - [LeetCode 99 - Recover Binary Search Tree](./LeetCode%2099%20-%20Recover%20Binary%20Search%20Tree.md) *(Medium)* — Detect 1 or 2 inorder inversions (`prev > curr`) and swap.
  - [LeetCode 230 - Kth Smallest Element in a BST](./LeetCode%20230%20-%20Kth%20Smallest%20Element%20in%20a%20BST.md) *(Medium)* — Iterative inorder early-exit at step $K$.
  - [LeetCode 235 - Lowest Common Ancestor of a Binary Search Tree](./LeetCode%20235%20-%20Lowest%20Common%20Ancestor%20of%20a%20Binary%20Search%20Tree.md) *(Medium)* — First node where `p` and `q` split sides in $O(1)$ space.
  - [LeetCode 96 - Unique Binary Search Trees](./LeetCode%2096%20-%20Unique%20Binary%20Search%20Trees.md) *(Medium)* — Catalan DP: $G(n) = \sum_{i=1}^n G(i-1)G(n-i)$.
  - [LeetCode 95 - Unique Binary Search Trees II](./LeetCode%2095%20-%20Unique%20Binary%20Search%20Trees%20II.md) *(Medium)* — Construct all Catalan BSTs via Divide & Conquer.

### Pattern 5: Trie (Prefix Tree)
- **Core Idea:** Store strings character-by-character in an $N$-ary tree (`children: dict`, `is_end: bool`) for $O(L)$ prefix/word lookup and DFS wildcard matching.
- **Problems:**
  - [LeetCode 208 - Implement Trie (Prefix Tree)](./LeetCode%20208%20-%20Implement%20Trie%20%28Prefix%20Tree%29.md) *(Medium)* — `insert`, `search`, `startsWith`.
  - [LeetCode 211 - Design Add and Search Words Data Structure](./LeetCode%20211%20-%20Design%20Add%20and%20Search%20Words%20Data%20Structure.md) *(Medium)* — Trie + DFS branching on wildcard `'.'`.

---

## 4. Cross-Chapter Bridges & Tradeoffs
- **Trees vs. Backtracking:** Trie + Grid DFS powers [LC 212 Word Search II](../10.%20Backtracking/LeetCode%20212%20-%20Word%20Search%20II.md), and root-to-leaf path collection appears in [10. Backtracking](../10.%20Backtracking/pattern.md).
- **Tree DP:** Problems like LC 124 and LC 1372 bridge directly into Tree DP in [12. Dynamic Programming](../12.%20Dynamic%20Programming/LeetCode%20337%20-%20House%20Robber%20III%20%28DP%20on%20Trees%29.md).
