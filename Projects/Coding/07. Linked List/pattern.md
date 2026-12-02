# Chapter 07: Linked List — Pattern Guide

> **Navigation:** [← Binary Search](../06.%20Binary%20Search/pattern.md) | [Coding Home](../README.md) | [Masterclass Index](../Coding%20-%20LeetCode%20Masterclass%20Index.md) | [Next: Trees →](../08.%20Trees/pattern.md)

---

## 1. Core Intuition & When to Reach for This Chapter

Linked List problems test **pointer discipline** and **$O(1)$ auxiliary space** manipulation. Almost every linked list problem reduces to 4 primitives: a **dummy/sentinel head** (eliminating head edge cases), **in-place pointer reversal**, **fast & slow runners**, and **HashMap + Doubly Linked List** for $O(1)$ cache eviction.

---

## 2. Pattern Ideation & Decision Flowchart

```mermaid
flowchart TD
    A["Linked List Problem"] --> B{"Cycle, midpoint, or<br/>Nth from end?"}
    B -- "Yes" --> P1["Pattern 1: Fast & Slow / Fixed-Gap Pointers"]
    A --> C{"Reversing whole list,<br/>sublist, or k-groups?"}
    C -- "Yes" --> P2["Pattern 2: In-Place Pointer Reversal"]
    A --> D{"Merging, adding, sorting,<br/>or cloning?"}
    D -- "Yes" --> P3["Pattern 3: Sentinel Splice, Merge Sort & Interweaving"]
    A --> E{"O(1) Cache (LRU / LFU)?"}
    E -- "Yes" --> P4["Pattern 4: HashMap + Doubly Linked List"]
```

---

## 3. Sub-Patterns, Templates & Chapter Problems

### Pattern 1: Fast & Slow Pointers (Floyd's Cycle & Fixed-Gap)
- **Core Idea:** Move `fast` 2x as fast as `slow` to find the **midpoint** or detect a **cycle**. Once they meet inside a cycle, resetting one pointer to `head` and advancing both by 1 locates the exact **cycle entry**. For *Nth from end*, give `fast` an $N$-step head start.
- **Problems:**
  - [LeetCode 141 - Linked List Cycle](./LeetCode%20141%20-%20Linked%20List%20Cycle.md) *(Easy)* — Floyd's tortoise & hare meeting check.
  - [LeetCode 142 - Linked List Cycle II](./LeetCode%20142%20-%20Linked%20List%20Cycle%20II.md) *(Medium)* — Reset `slow = head`, advance by 1 to find cycle entry.
  - [LeetCode 287 - Find the Duplicate Number](./LeetCode%20287%20-%20Find%20the%20Duplicate%20Number.md) *(Medium)* — Treat `nums[i]` as `next` pointer and apply LC 142.
  - [LeetCode 19 - Remove Nth Node From End of List](./LeetCode%2019%20-%20Remove%20Nth%20Node%20From%20End%20of%20List.md) *(Medium)* — Sentinel head + $N$-step lead-follow gap.

### Pattern 2: In-Place Pointer Reversal
- **Core Idea:** Track `prev, curr, nxt = curr.next`, flip `curr.next = prev`, and advance. Combine with midpoint finding (`slow/fast`) for Reorder List, or anchor `group_prev` for $k$-group reversal.
- **Template:**
  ```python
  prev, curr = None, head
  while curr:
      nxt = curr.next
      curr.next = prev
      prev, curr = curr, nxt
  return prev
  ```
- **Problems:**
  - [LeetCode 206 - Reverse Linked List](./LeetCode%20206%20-%20Reverse%20Linked%20List.md) *(Easy)* — Iterative & recursive reversal.
  - [LeetCode 92 - Reverse Linked List II](./LeetCode%2092%20-%20Reverse%20Linked%20List%20II.md) *(Medium)* — 1-pass head-insertion reversal between `[left, right]`.
  - [LeetCode 25 - Reverse Nodes in k-Group](./LeetCode%2025%20-%20Reverse%20Nodes%20in%20k-Group.md) *(Hard)* — Segmented reversal with `group_prev` & `kth` lookahead.
  - [LeetCode 143 - Reorder List](./LeetCode%20143%20-%20Reorder%20List.md) *(Medium)* — Midpoint split + reverse second half + interleave.

### Pattern 3: Sentinel Splice, Merge Sort & Interweaving
- **Core Idea:** Use a `dummy = ListNode(0)` node so `tail.next` logic is uniform. Merge $K$ lists with Divide & Conquer ($O(N \log K)$) or a Min-Heap, sort a list via top-down Merge Sort, or interweave cloned nodes (`A -> A' -> B -> B'`) for $O(1)$ space deep copy.
- **Problems:**
  - [LeetCode 2 - Add Two Numbers](./LeetCode%202%20-%20Add%20Two%20Numbers.md) *(Medium)* — Parallel traversal with `carry` & sentinel head.
  - [LeetCode 21 - Merge Two Sorted Lists](./LeetCode%2021%20-%20Merge%20Two%20Sorted%20Lists.md) *(Easy)* — Sentinel node in-place pointer splice.
  - [LeetCode 23 - Merge k Sorted Lists](./LeetCode%2023%20-%20Merge%20k%20Sorted%20Lists.md) *(Hard)* — Pairwise Divide & Conquer merge (or Min-Heap).
  - [LeetCode 148 - Sort List](./LeetCode%20148%20-%20Sort%20List.md) *(Medium)* — Midpoint split + Merge Sort in $O(N \log N)$.
  - [LeetCode 138 - Copy List with Random Pointer](./LeetCode%20138%20-%20Copy%20List%20with%20Random%20Pointer.md) *(Medium)* — Interweaving node duplication in $O(1)$ auxiliary space.

### Pattern 4: HashMap + Doubly Linked List ($O(1)$ Cache Design)
- **Core Idea:** A HashMap gives $O(1)$ key lookup to a node; a Doubly Linked List gives $O(1)$ removal from the middle and $O(1)$ insertion at the head/tail for recency tracking.
- **Problems:**
  - [LeetCode 146 - LRU Cache](./LeetCode%20146%20-%20LRU%20Cache.md) *(Medium)* — `dict[key -> Node]` + sentinel-bounded Doubly Linked List.
  - [LeetCode 460 - LFU Cache](./LeetCode%20460%20-%20LFU%20Cache.md) *(Hard)* — `key_map` + `freq -> DoublyLinkedList` + `min_freq` tracker.

---

## 4. Cross-Chapter Bridges & Tradeoffs
- **Merge K Lists (LC 23):** Pairwise Divide & Conquer uses $O(1)$ extra space (iterative) vs. $O(K)$ heap space in [09. Heap & Priority Queue](../09.%20Heap%20%26%20Priority%20Queue/pattern.md).
