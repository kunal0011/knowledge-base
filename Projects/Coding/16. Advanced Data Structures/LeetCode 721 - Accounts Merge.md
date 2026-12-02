---
date: "2026-12-03"
type: leetcode-solution
category: "Advanced Data Structures"
folder: "16. Advanced Data Structures"
title: "LeetCode 721: Accounts Merge"
tags:
  - leetcode
  - coding
  - union-find
  - dsu
  - graph
  - meta
  - google
---

# LeetCode 721: Accounts Merge

**Target Companies:** Meta, Google, Amazon, Microsoft  
**Difficulty:** Medium  
**Topic:** Disjoint Set Union (DSU / Union-Find)

---

### Problem Statement

Given a list of `accounts` where `accounts[i] = [name, email_1, email_2, ...]`, merge accounts that share at least one common email (even if they belong to the same person transitively). Return each merged account as `[name, sorted_emails...]`.

---

### Key Idea & Intuition

1. Treat each account index `0 .. N-1` as a node in a **Disjoint Set Union (DSU)**.
2. Iterate over every `email` in `accounts[i]`:
   - If `email` was already seen in account `email_to_id[email]`, call `union(i, email_to_id[email])`.
   - Otherwise, set `email_to_id[email] = i`.
3. Group all emails by `find(email_to_id[email])`, sort each group's emails, and prepend `accounts[root_id][0]`.

---

### Implementations

#### Python 3
```python
from collections import defaultdict

class Solution:
    def accountsMerge(self, accounts: list[list[str]]) -> list[list[str]]:
        n = len(accounts)
        parent = list(range(n))
        rank = [0] * n

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra == rb:
                return
            if rank[ra] < rank[rb]:
                ra, rb = rb, ra
            parent[rb] = ra
            if rank[ra] == rank[rb]:
                rank[ra] += 1

        email_to_acc = {}
        for i, acc in enumerate(accounts):
            for email in acc[1:]:
                if email in email_to_acc:
                    union(i, email_to_acc[email])
                else:
                    email_to_acc[email] = i

        groups = defaultdict(list)
        for email, acc_id in email_to_acc.items():
            groups[find(acc_id)].append(email)

        return [[accounts[root][0]] + sorted(emails) for root, emails in groups.items()]
```

---

### Complexity
- **Time:** $O(NK \log(NK))$ where $N$ is number of accounts and $K$ is max emails per account (dominated by sorting emails; DSU ops are $O(NK \cdot \alpha(N))$).
- **Space:** $O(NK)$.
