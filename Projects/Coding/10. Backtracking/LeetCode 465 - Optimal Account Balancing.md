---
date: "2026-11-27"
type: leetcode-solution
category: "Backtracking"
folder: "10. Backtracking"
title: "LeetCode 465: Optimal Account Balancing"
tags:
  - leetcode
  - coding
  - backtracking
  - bitmask-dp
  - google
  - uber
---

# LeetCode 465: Optimal Account Balancing

**Target Companies:** Google, Uber, Airbnb, Stripe  
**Difficulty:** Hard  
**Topic:** Net-Balance Debt Settling Backtracking

---

### Problem Statement

You are given an array of transactions `transactions` where `transactions[i] = [from_i, to_i, amount_i]` indicates that the person with ID `from_i` gave `amount_i` to the person with ID `to_i`.

Return *the minimum number of transactions required to settle the debt*.

---

### Input & Output Formats & Constraints

- **Input:** `transactions: List[List[int]]`
- **Output:** `int`
- **Constraints:**
  - $1 \le \text{transactions.length} \le 8$
  - $0 \le \text{from}_i, \text{to}_i < 12$, $\text{from}_i \ne \text{to}_i$
  - $1 \le \text{amount}_i \le 100$

---

### Key Idea & Intuition

Compute the net balance of every person (`balance[to] += amt`, `balance[from] -= amt`), and discard anyone with `balance == 0`.
Now we have a list `debts` of non-zero balances. To settle person `idx` (`debts[idx] != 0`):
- Pick any future person `i > idx` with **opposite sign** (`debts[i] * debts[idx] < 0`).
- Transfer all of `debts[idx]` into `debts[i]` (`debts[i] += debts[idx]`), recurse from `idx + 1`, and backtrack (`debts[i] -= debts[idx]`).
- **Pruning:** Skip duplicate debt values at the same level, and if `debts[i] + debts[idx] == 0` (exact cancellation), break immediately because pairing exact opposites is always optimal!

---

### Solution Approach (Step-by-Step)

1. Compute net balances for all participants; filter to `debts = [b for b in balances.values() if b != 0]`.
2. Define `dfs(idx)`:
   - Skip zeros: `while idx < len(debts) and debts[idx] == 0: idx += 1`.
   - If `idx == len(debts)`: return `0`.
   - Try settling `debts[idx]` with each `i > idx` having `debts[i] * debts[idx] < 0` (skipping seen values of `debts[i]`):
     - `debts[i] += debts[idx]`
     - `best = min(best, 1 + dfs(idx + 1))`
     - `debts[i] -= debts[idx]`
     - If `debts[i] + debts[idx] == 0`: break (exact match pruning).
   - Return `best`.

---

### Visual Algorithm Walkthrough

```
transactions = [[0,1,10], [2,0,5]]
Net balances: 0 -> -5, 1 -> +10, 2 -> -5
debts = [-5, 10, -5]

idx=0 (-5) settles with i=1 (+10): debts=[-5, 5, -5], 1 tx
idx=1 (+5) settles with i=2 (-5):  debts=[-5, 5, 0],  1 tx
Total = 2 transactions
```

---

### Solved Examples with Multiple Inputs

#### Example 1
- **Input:** `[[0,1,10],[2,0,5]]`
- **Output:** `2`

#### Example 2
- **Input:** `[[0,1,10],[1,0,1],[1,2,5],[2,0,5]]`
- **Output:** `1`

---

### Multi-Language Implementations

#### 1. Python 3 (Clean, Typed)
```python
from collections import defaultdict
from typing import List

class Solution:
    def minTransfers(self, transactions: List[List[int]]) -> int:
        balance: dict[int, int] = defaultdict(int)
        for frm, to, amt in transactions:
            balance[frm] -= amt
            balance[to] += amt

        debts = [b for b in balance.values() if b != 0]
        n = len(debts)

        def dfs(idx: int) -> int:
            while idx < n and debts[idx] == 0:
                idx += 1
            if idx == n:
                return 0

            best = float("inf")
            seen: set[int] = set()
            for i in range(idx + 1, n):
                if debts[i] * debts[idx] < 0 and debts[i] not in seen:
                    seen.add(debts[i])
                    debts[i] += debts[idx]
                    best = min(best, 1 + dfs(idx + 1))
                    debts[i] -= debts[idx]
                    if debts[i] + debts[idx] == 0:
                        break
            return int(best)

        return dfs(0)
```

#### 2. C++ (C++17 / STL)
```cpp
#include <algorithm>
#include <climits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

class Solution {
    int dfs(int idx, std::vector<int>& debts) {
        int n = static_cast<int>(debts.size());
        while (idx < n && debts[idx] == 0) ++idx;
        if (idx == n) return 0;

        int best = INT_MAX;
        std::unordered_set<int> seen;
        for (int i = idx + 1; i < n; ++i) {
            if (1LL * debts[i] * debts[idx] < 0 && seen.insert(debts[i]).second) {
                debts[i] += debts[idx];
                best = std::min(best, 1 + dfs(idx + 1, debts));
                debts[i] -= debts[idx];
                if (debts[i] + debts[idx] == 0) break;
            }
        }
        return best;
    }

public:
    int minTransfers(const std::vector<std::vector<int>>& transactions) {
        std::unordered_map<int, int> bal;
        for (const auto& t : transactions) {
            bal[t[0]] -= t[2];
            bal[t[1]] += t[2];
        }
        std::vector<int> debts;
        for (const auto& [_, b] : bal) {
            if (b != 0) debts.push_back(b);
        }
        return dfs(0, debts);
    }
};
```

#### 3. Java (Modern, Typed)
```java
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

class Solution {
    public int minTransfers(int[][] transactions) {
        Map<Integer, Integer> bal = new HashMap<>();
        for (int[] t : transactions) {
            bal.put(t[0], bal.getOrDefault(t[0], 0) - t[2]);
            bal.put(t[1], bal.getOrDefault(t[1], 0) + t[2]);
        }
        List<Integer> debts = new ArrayList<>();
        for (int b : bal.values()) {
            if (b != 0) debts.add(b);
        }
        return dfs(0, debts);
    }

    private int dfs(int idx, List<Integer> debts) {
        int n = debts.size();
        while (idx < n && debts.get(idx) == 0) idx++;
        if (idx == n) return 0;

        int best = Integer.MAX_VALUE;
        Set<Integer> seen = new HashSet<>();
        int curr = debts.get(idx);
        for (int i = idx + 1; i < n; i++) {
            int next = debts.get(i);
            if ((long) curr * next < 0 && seen.add(next)) {
                debts.set(i, next + curr);
                best = Math.min(best, 1 + dfs(idx + 1, debts));
                debts.set(i, next);
                if (next + curr == 0) break;
            }
        }
        return best;
    }
}
```

---

### Complexity Analysis

- **Time Complexity:** $O((N - 1)!)$ worst case where $N \le 12$ is the number of non-zero balances; pruning makes it instant in practice.
- **Space Complexity:** $O(N)$ for recursion and `debts`.

---

### Takeaway Pattern & Interview Traps

1. **Exact-Match Pruning:** If `debts[i] == -debts[idx]`, settling those two together removes *two* non-zero debts in a single transaction, which is provably optimal.
