# Chapter 07: Linked List — Pattern Guide

> **Navigation:** [← Binary Search](../06.%20Binary%20Search/pattern.md) | [Coding Home](../README.md) | [Masterclass Index](../Coding%20-%20LeetCode%20Masterclass%20Index.md) | [Next: Trees →](../08.%20Trees/pattern.md)

---

## 1. Core Intuition & Complexity Cheat Sheet

Linked List problems test **pointer discipline** and **$O(1)$ auxiliary space** manipulation. Almost every linked list problem reduces to 4 primitives: a **dummy/sentinel head** (eliminating head edge cases), **in-place pointer reversal**, **fast & slow runners**, and **HashMap + Doubly Linked List** for $O(1)$ cache eviction.

| Variety | Key Pointer Primitive | Time | Space |
| :--- | :--- | :--- | :--- |
| Fast & Slow / Fixed-Gap | `slow +1`, `fast +2` (or $N$-gap) | $O(N)$ | $O(1)$ |
| In-Place Reversal / $k$-Group | `prev, curr, nxt` | $O(N)$ | $O(1)$ |
| Merge Sort on List | Midpoint split + sentinel merge | $O(N \log N)$ | $O(\log N)$ stack |
| $O(1)$ Cache (LRU / LFU) | `dict` + Sentinel Doubly Linked List | $O(1)$ per op | $O(\text{cap})$ |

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

## 3. Sub-Patterns, Short Notes, Techniques & Chapter Problems

### Pattern 1: Fast & Slow Pointers (Floyd's Cycle & Fixed-Gap)
- **Core Idea:** Move `fast` 2x as fast as `slow` to find the **midpoint** or detect a **cycle**.
- **Short Notes & Techniques by Variety:**
  - **Cycle Entry Proof (LC 142, LC 287):** If distance from head to cycle entry is $a$, entry to meeting point is $b$, and remaining cycle is $c$, then $2(a + b) = a + b + k(b + c) \implies a = (k-1)(b+c) + c$. Resetting `slow = head` and advancing both by 1 guarantees they meet at the **cycle entry**!
  - **Midpoint Variant (Split vs. Second Half):** For *Sort List* / *Reorder List*, you need `slow` to stop at the **end of the first half** so you can cut `slow.next = None`! Initialize `slow, fast = head, head.next` (or track `prev` before `slow`).
  - **Fixed $N$-Gap (LC 19):** Start **both** `slow` and `fast` at `dummy = ListNode(0, head)`. Advance `fast` by `n` steps; then advance both until `fast.next is None` — `slow` lands right *before* the node to delete!
- **Common Pitfalls:** In *Find the Duplicate Number* (LC 287), starting `slow = fast = 0` inside a `while True` loop (do-while) so `slow == fast` doesn't exit immediately on iteration 0.
- **Problems:**
  - [LeetCode 141 - Linked List Cycle](./LeetCode%20141%20-%20Linked%20List%20Cycle.md) *(Easy)* — Floyd's tortoise & hare meeting check.
  - [LeetCode 142 - Linked List Cycle II](./LeetCode%20142%20-%20Linked%20List%20Cycle%20II.md) *(Medium)* — Reset `slow = head`, advance by 1 to find cycle entry.
  - [LeetCode 287 - Find the Duplicate Number](./LeetCode%20287%20-%20Find%20the%20Duplicate%20Number.md) *(Medium)* — Treat `nums[i]` as `next` pointer and apply LC 142.
  - [LeetCode 19 - Remove Nth Node From End of List](./LeetCode%2019%20-%20Remove%20Nth%20Node%20From%20End%20of%20List.md) *(Medium)* — Sentinel head + $N$-step lead-follow gap.

---

### Pattern 2: In-Place Pointer Reversal
- **Core Idea:** Track `prev, curr, nxt = curr.next`, flip `curr.next = prev`, and advance.
- **Short Notes & Techniques by Variety:**
  - **1-Pass Sublist Reversal `[left, right]` (LC 92):** Walk `prev` to node `left - 1`, set `curr = prev.next`. Repeat `right - left` times: pluck `nxt = curr.next`, splice `curr.next = nxt.next`, `nxt.next = prev.next`, `prev.next = nxt` (head-insertion!).
  - **$k$-Group Reversal (LC 25):** Anchor `group_prev = dummy`. Find `kth = get_kth(group_prev, k)`; if `None`, break! Set `group_next = kth.next`, reverse `[group_prev.next .. kth]` with initial `prev = group_next` (connects reversed tail to `group_next` automatically!), then set `tmp = group_prev.next; group_prev.next = kth; group_prev = tmp`.
  - **Reorder List (LC 143):** (1) Split at midpoint, (2) reverse second half, (3) interleave `l1, l2` saving `tmp1, tmp2 = l1.next, l2.next`.
- **Common Pitfalls:** Losing `group_prev.next` (the old head / new tail of the $k$-group) before updating `group_prev` in LC 25; forgetting `slow.next = None` when splitting halves in LC 143 / LC 148.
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

---

### Pattern 3: Sentinel Splice, Merge Sort & Interweaving
- **Core Idea:** Use a `dummy = ListNode(0)` node so `tail.next` logic is uniform.
- **Short Notes & Techniques by Variety:**
  - **Add Two Numbers (LC 2):** Loop `while l1 or l2 or carry:` so the final carry (`9 + 1 = 10`) is never forgotten!
  - **Merge $K$ Lists (LC 23):** Pairwise bottom-up merge (`step = 1, 2, 4, ...`) achieves $O(N \log K)$ time and **$O(1)$ extra space**; Min-Heap uses `(node.val, idx, node)` (include `idx` tiebreaker because `ListNode` is not `<`-comparable in Python!).
  - **Copy List with Random Pointer in $O(1)$ Space (LC 138):** 3-pass interweave: (1) insert clone `A'` right after `A` (`A -> A' -> B -> B'`), (2) set `A'.random = A.random.next` (if `A.random`), (3) unweave original and cloned lists cleanly.
- **Problems:**
  - [LeetCode 2 - Add Two Numbers](./LeetCode%202%20-%20Add%20Two%20Numbers.md) *(Medium)* — Parallel traversal with `carry` & sentinel head.
  - [LeetCode 21 - Merge Two Sorted Lists](./LeetCode%2021%20-%20Merge%20Two%20Sorted%20Lists.md) *(Easy)* — Sentinel node in-place pointer splice.
  - [LeetCode 23 - Merge k Sorted Lists](./LeetCode%2023%20-%20Merge%20k%20Sorted%20Lists.md) *(Hard)* — Pairwise Divide & Conquer merge (or Min-Heap).
  - [LeetCode 148 - Sort List](./LeetCode%20148%20-%20Sort%20List.md) *(Medium)* — Midpoint split + Merge Sort in $O(N \log N)$.
  - [LeetCode 138 - Copy List with Random Pointer](./LeetCode%20138%20-%20Copy%20List%20with%20Random%20Pointer.md) *(Medium)* — Interweaving node duplication in $O(1)$ auxiliary space.

---

### Pattern 4: HashMap + Doubly Linked List ($O(1)$ Cache Design)
- **Core Idea:** A HashMap gives $O(1)$ key lookup to a node; a Doubly Linked List gives $O(1)$ removal from the middle and $O(1)$ insertion at the head/tail for recency tracking.
- **Short Notes & Techniques by Variety:**
  - **LRU Cache (LC 146):** Always bound the DLL with dummy `head` and `tail` sentinels (`head.next = tail; tail.prev = head`) so `remove(node)` and `insert_mru(node)` never check `None`! Store `key` *inside* each node so evicting `head.next` lets you `del cache[lru.key]`.
  - **LFU Cache (LC 460):** Maintain `key_to_node`, `freq_to_dll = defaultdict(DLL)`, and `min_freq`. On `get`/`put` hit, move node from `freq` DLL to `freq + 1` DLL; if `freq == min_freq` and `freq` DLL becomes empty, increment `min_freq += 1`. On new key insert, always reset `min_freq = 1`!
- **Common Pitfalls:** In *LRU*, forgetting to check `capacity == 0` or forgetting to store `key` inside `Node`; in *LFU*, forgetting to reset `min_freq = 1` when inserting a brand-new key.
- **Problems:**
  - [LeetCode 146 - LRU Cache](./LeetCode%20146%20-%20LRU%20Cache.md) *(Medium)* — `dict[key -> Node]` + sentinel-bounded Doubly Linked List.
  - [LeetCode 460 - LFU Cache](./LeetCode%20460%20-%20LFU%20Cache.md) *(Hard)* — `key_map` + `freq -> DoublyLinkedList` + `min_freq` tracker.

---

## 4. Quick-Reference Variety Matrix

| If You See... | Use This Technique | Key Detail |
| :--- | :--- | :--- |
| Cycle detection / Cycle start | Floyd's `slow, fast` | Reset `slow = head`, step +1/+1 |
| Delete $N$-th from end | `dummy` + $N$-step gap | Stop `fast.next is None` |
| Reverse sublist / $k$-group | `dummy` + `group_prev` + `prev = group_next` | Save `group_prev.next` before relink |
| $O(1)$ LRU / LFU Cache | `dict` + Sentinel DLL | Store `key` in `Node` for map eviction |

---

## 5. Cross-Chapter Bridges & Tradeoffs
- **Merge K Lists (LC 23):** Pairwise Divide & Conquer uses $O(1)$ extra space (iterative) vs. $O(K)$ heap space in [09. Heap & Priority Queue](../09.%20Heap%20%26%20Priority%20Queue/pattern.md).