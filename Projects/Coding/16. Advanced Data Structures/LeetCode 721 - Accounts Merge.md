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

#### C++
```cpp
class Solution {
    vector<int> parent, rnk;

    int find(int x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    }

    void unite(int a, int b) {
        int ra = find(a), rb = find(b);
        if (ra == rb) return;
        if (rnk[ra] < rnk[rb]) swap(ra, rb);
        parent[rb] = ra;
        if (rnk[ra] == rnk[rb]) rnk[ra]++;
    }

public:
    vector<vector<string>> accountsMerge(vector<vector<string>>& accounts) {
        int n = accounts.size();
        parent.resize(n);
        rnk.assign(n, 0);
        iota(parent.begin(), parent.end(), 0);

        unordered_map<string, int> emailToAcc;
        for (int i = 0; i < n; ++i) {
            for (int j = 1; j < (int)accounts[i].size(); ++j) {
                auto [it, inserted] = emailToAcc.emplace(accounts[i][j], i);
                if (!inserted) unite(i, it->second);
            }
        }

        unordered_map<int, vector<string>> groups;
        for (const auto& [email, id] : emailToAcc) {
            groups[find(id)].push_back(email);
        }

        vector<vector<string>> res;
        for (auto& [root, emails] : groups) {
            sort(emails.begin(), emails.end());
            vector<string> merged = {accounts[root][0]};
            merged.insert(merged.end(), emails.begin(), emails.end());
            res.push_back(move(merged));
        }
        return res;
    }
};
```

#### Java
```java
class Solution {
    private int[] parent, rank;

    private int find(int x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    }

    private void union(int a, int b) {
        int ra = find(a), rb = find(b);
        if (ra == rb) return;
        if (rank[ra] < rank[rb]) { int t = ra; ra = rb; rb = t; }
        parent[rb] = ra;
        if (rank[ra] == rank[rb]) rank[ra]++;
    }

    public List<List<String>> accountsMerge(List<List<String>> accounts) {
        int n = accounts.size();
        parent = new int[n];
        rank = new int[n];
        for (int i = 0; i < n; i++) parent[i] = i;

        Map<String, Integer> emailToAcc = new HashMap<>();
        for (int i = 0; i < n; i++) {
            List<String> acc = accounts.get(i);
            for (int j = 1; j < acc.size(); j++) {
                String email = acc.get(j);
                Integer prev = emailToAcc.putIfAbsent(email, i);
                if (prev != null) union(i, prev);
            }
        }

        Map<Integer, List<String>> groups = new HashMap<>();
        for (var entry : emailToAcc.entrySet()) {
            groups.computeIfAbsent(find(entry.getValue()), k -> new ArrayList<>())
                  .add(entry.getKey());
        }

        List<List<String>> res = new ArrayList<>();
        for (var entry : groups.entrySet()) {
            List<String> emails = entry.getValue();
            Collections.sort(emails);
            List<String> merged = new ArrayList<>();
            merged.add(accounts.get(entry.getKey()).get(0));
            merged.addAll(emails);
            res.add(merged);
        }
        return res;
    }
}
```

---

### Complexity
- **Time:** $O(NK \log(NK))$ where $N$ is number of accounts and $K$ is max emails per account (dominated by sorting emails; DSU ops are $O(NK \cdot \alpha(N))$).
- **Space:** $O(NK)$.
