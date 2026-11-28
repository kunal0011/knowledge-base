---
date: "2026-11-27"
type: leetcode-solution
category: "Linked List"
folder: "07. Linked List"
title: "LeetCode 142: Linked List Cycle II"
tags:
  - leetcode
  - coding
  - linked-list
  - two-pointers
  - amazon
  - microsoft
---

# LeetCode 142: Linked List Cycle II

**Target Companies:** Amazon, Microsoft, Apple, Meta  
**Difficulty:** Medium  
**Topic:** Floyd's Cycle Entry Point Detection

---

### Problem Statement

Given the `head` of a linked list, return *the node where the cycle begins*. If there is no cycle, return `null`.

Do **not** modify the linked list. Can you solve it using $O(1)$ (constant) memory?

---

### Input & Output Formats & Constraints

- **Input:** `head: Optional[ListNode]`
- **Output:** `Optional[ListNode]`
- **Constraints:**
  - Number of nodes in `[0, 10^4]`.
  - $-10^5 \le \text{Node.val} \le 10^5$

---

### Key Idea & Intuition

Let $a$ be the distance from `head` to the cycle entry, $b$ be the distance from cycle entry to the meeting point, and $c$ be the remaining cycle length ($b + c = L$).
When `slow` and `fast` meet:
- `slow` traveled $a + b$.
- `fast` traveled $2(a + b) = a + b + kL \implies a + b = kL \implies a = (k - 1)L + c$.
Therefore, starting one pointer at `head` and another at the meeting point, advancing both 1 step at a time, they are **guaranteed** to meet at the cycle entry!

---

### Solution Approach (Step-by-Step)

1. Initialize `slow = fast = head`.
2. Advance `slow` by 1 and `fast` by 2 until `fast` reaches `None` (no cycle) or `slow == fast`.
3. Reset `slow = head`.
4. While `slow != fast`: advance both by 1.
5. Return `slow`.

---

### Visual Algorithm Walkthrough

```
3 -> 2 -> 0 -> -4
     ^          |
     |__________|
a = 1 (3->2), L = 3 (2->0->-4->2)
Meet at -4 (b=2, c=1).
Reset slow=3, fast=-4. Advance 1 step: slow=2, fast=2 -> Entry is 2!
```

---

### Solved Examples with Multiple Inputs

#### Example 1
- **Input:** `head = [3,2,0,-4]`, `pos = 1`
- **Output:** Node with value `2`

#### Example 2
- **Input:** `head = [1]`, `pos = -1`
- **Output:** `null`

---

### Multi-Language Implementations

#### 1. Python 3 (Clean, Typed)
```python
from typing import Optional

class ListNode:
    def __init__(self, x: int):
        self.val = x
        self.next: Optional['ListNode'] = None

class Solution:
    def detectCycle(self, head: Optional[ListNode]) -> Optional[ListNode]:
        slow = fast = head
        while fast and fast.next:
            slow = slow.next  # type: ignore[union-attr]
            fast = fast.next.next
            if slow == fast:
                slow = head
                while slow != fast:
                    slow = slow.next  # type: ignore[union-attr]
                    fast = fast.next  # type: ignore[union-attr]
                return slow
        return None
```

#### 2. C++ (C++17 / STL)
```cpp
struct ListNode {
    int val;
    ListNode* next;
    ListNode(int x) : val(x), next(nullptr) {}
};

class Solution {
public:
    ListNode* detectCycle(ListNode* head) {
        ListNode* slow = head;
        ListNode* fast = head;
        while (fast && fast->next) {
            slow = slow->next;
            fast = fast->next->next;
            if (slow == fast) {
                slow = head;
                while (slow != fast) {
                    slow = slow->next;
                    fast = fast->next;
                }
                return slow;
            }
        }
        return nullptr;
    }
};
```

#### 3. Java (Modern, Typed)
```java
class ListNode {
    int val;
    ListNode next;
    ListNode(int x) { val = x; }
}

public class Solution {
    public ListNode detectCycle(ListNode head) {
        ListNode slow = head, fast = head;
        while (fast != null && fast.next != null) {
            slow = slow.next;
            fast = fast.next.next;
            if (slow == fast) {
                slow = head;
                while (slow != fast) {
                    slow = slow.next;
                    fast = fast.next;
                }
                return slow;
            }
        }
        return null;
    }
}
```

---

### Complexity Analysis

- **Time Complexity:** $O(N)$ — Phase 1 takes $\le 2N$ steps; Phase 2 takes $a < N$ steps.
- **Space Complexity:** $O(1)$.

---

### Takeaway Pattern & Interview Traps

1. **Same Reduction as `LC 287 (Find the Duplicate Number)`:** `LC 287` treats array values as `next` pointers and applies this exact two-phase Floyd algorithm.
