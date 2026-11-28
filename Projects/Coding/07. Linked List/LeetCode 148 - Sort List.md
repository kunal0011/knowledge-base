---
date: "2026-11-27"
type: leetcode-solution
category: "Linked List"
folder: "07. Linked List"
title: "LeetCode 148: Sort List"
tags:
  - leetcode
  - coding
  - linked-list
  - merge-sort
  - divide-and-conquer
  - google
  - amazon
---

# LeetCode 148: Sort List

**Target Companies:** Google, Amazon, Microsoft, ByteDance  
**Difficulty:** Medium  
**Topic:** Top-Down Merge Sort on Linked List

---

### Problem Statement

Given the `head` of a linked list, return *the list after sorting it in **ascending order***.

Follow up: Can you sort the linked list in $O(n \log n)$ time and $O(1)$ memory (i.e. constant space)?

---

### Input & Output Formats & Constraints

- **Input:** `head: Optional[ListNode]`
- **Output:** `Optional[ListNode]`
- **Constraints:**
  - Number of nodes in $[0, 5 \times 10^4]$.
  - $-10^5 \le \text{Node.val} \le 10^5$

---

### Key Idea & Intuition

Merge Sort is ideal for linked lists because:
- Splitting at the middle takes $O(N)$ using fast/slow pointers (with `fast = head.next` so the left half ends at `slow`).
- Merging two sorted lists takes $O(N)$ time and $O(1)$ extra space (no auxiliary array needed, unlike array merge sort!).

---

### Solution Approach (Step-by-Step)

1. Base case: if `not head or not head.next`, return `head`.
2. Split into two halves: `slow = head, fast = head.next`; advance `slow` by 1 and `fast` by 2; set `mid = slow.next; slow.next = None`.
3. Recursively sort `left = sortList(head)` and `right = sortList(mid)`.
4. Merge `left` and `right` using a dummy head and return `dummy.next`.

---

### Visual Algorithm Walkthrough

```
[4, 2, 1, 3]
  split -> [4, 2] and [1, 3]
  split -> [4], [2] and [1], [3]
  merge -> [2, 4] and [1, 3]
  merge -> [1, 2, 3, 4]
```

---

### Solved Examples with Multiple Inputs

#### Example 1
- **Input:** `head = [4, 2, 1, 3]`
- **Output:** `[1, 2, 3, 4]`

#### Example 2
- **Input:** `head = [-1, 5, 3, 4, 0]`
- **Output:** `[-1, 0, 3, 4, 5]`

---

### Multi-Language Implementations

#### 1. Python 3 (Clean, Typed)
```python
from typing import Optional

class ListNode:
    def __init__(self, val: int = 0, next: Optional['ListNode'] = None):
        self.val = val
        self.next = next

class Solution:
    def sortList(self, head: Optional[ListNode]) -> Optional[ListNode]:
        if not head or not head.next:
            return head

        slow, fast = head, head.next
        while fast and fast.next:
            slow = slow.next  # type: ignore[assignment]
            fast = fast.next.next

        mid = slow.next
        slow.next = None

        left = self.sortList(head)
        right = self.sortList(mid)
        return self._merge(left, right)

    def _merge(self, l1: Optional[ListNode], l2: Optional[ListNode]) -> Optional[ListNode]:
        dummy = tail = ListNode(0)
        while l1 and l2:
            if l1.val <= l2.val:
                tail.next = l1
                l1 = l1.next
            else:
                tail.next = l2
                l2 = l2.next
            tail = tail.next
        tail.next = l1 or l2
        return dummy.next
```

#### 2. C++ (C++17 / STL)
```cpp
struct ListNode {
    int val;
    ListNode* next;
    ListNode(int x = 0, ListNode* n = nullptr) : val(x), next(n) {}
};

class Solution {
    ListNode* merge(ListNode* l1, ListNode* l2) {
        ListNode dummy(0);
        ListNode* tail = &dummy;
        while (l1 && l2) {
            if (l1->val <= l2->val) {
                tail->next = l1;
                l1 = l1->next;
            } else {
                tail->next = l2;
                l2 = l2->next;
            }
            tail = tail->next;
        }
        tail->next = l1 ? l1 : l2;
        return dummy.next;
    }
public:
    ListNode* sortList(ListNode* head) {
        if (!head || !head->next) return head;
        ListNode* slow = head;
        ListNode* fast = head->next;
        while (fast && fast->next) {
            slow = slow->next;
            fast = fast->next->next;
        }
        ListNode* mid = slow->next;
        slow->next = nullptr;
        return merge(sortList(head), sortList(mid));
    }
};
```

#### 3. Java (Modern, Typed)
```java
class ListNode {
    int val;
    ListNode next;
    ListNode(int val) { this.val = val; }
}

class Solution {
    public ListNode sortList(ListNode head) {
        if (head == null || head.next == null) return head;
        ListNode slow = head, fast = head.next;
        while (fast != null && fast.next != null) {
            slow = slow.next;
            fast = fast.next.next;
        }
        ListNode mid = slow.next;
        slow.next = null;
        return merge(sortList(head), sortList(mid));
    }

    private ListNode merge(ListNode l1, ListNode l2) {
        ListNode dummy = new ListNode(0), tail = dummy;
        while (l1 != null && l2 != null) {
            if (l1.val <= l2.val) {
                tail.next = l1;
                l1 = l1.next;
            } else {
                tail.next = l2;
                l2 = l2.next;
            }
            tail = tail.next;
        }
        tail.next = (l1 != null) ? l1 : l2;
        return dummy.next;
    }
}
```

---

### Complexity Analysis

- **Time Complexity:** $O(N \log N)$ — $\log N$ levels, $O(N)$ split + merge per level.
- **Space Complexity:** $O(\log N)$ recursion stack (or $O(1)$ using iterative bottom-up merge sort).

---

### Takeaway Pattern & Interview Traps

1. **Initialize `fast = head.next`:** For a 2-node list `[2, 1]`, `fast = head` would leave `slow` at the 2nd node, causing infinite recursion! Starting `fast = head.next` guarantees `slow` stops at the 1st node and splits `[2]` and `[1]`.
