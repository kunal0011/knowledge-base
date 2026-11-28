---
date: "2026-11-27"
type: leetcode-solution
category: "Queue"
folder: "05. Queue"
title: "LeetCode 649: Dota2 Senate"
tags:
  - leetcode
  - coding
  - queue
  - greedy
  - google
  - amazon
---

# LeetCode 649: Dota2 Senate

**Target Companies:** Google, Amazon, Meta  
**Difficulty:** Medium  
**Topic:** Two-Queue Round-Robin Simulation

---

### Problem Statement

In the world of Dota2, there are two parties: the `Radiant` (`'R'`) and the `Dire` (`'D'`). Each senator can either ban one senator's right in this and all following rounds, or announce the victory if all remaining senators are from the same party.

Given a string `senate` representing each senator's party, predict which party will finally announce the victory (`"Radiant"` or `"Dire"`), assuming every senator plays optimally.

---

### Input & Output Formats & Constraints

- **Input:** `senate: str`
- **Output:** `str` (`"Radiant"` or `"Dire"`)
- **Constraints:**
  - $1 \le \text{senate.length} \le 10^4$
  - `senate[i]` is `'R'` or `'D'`.

---

### Key Idea & Intuition

Each senator's optimal move is to ban the **earliest upcoming** opposing senator so they don't get a turn to ban someone on our side.
Use two FIFO queues (`radiant` and `dire`) storing the **turn indices** of senators:
- Pop `r = radiant.popleft()` and `d = dire.popleft()`.
- Whoever has the smaller index acts first, bans the other permanently, and re-enters their own queue at index `winner + n` for the next round!

---

### Solution Approach (Step-by-Step)

1. Populate `rad` and `dire` queues with indices `0 .. n - 1`.
2. While both `rad` and `dire` are non-empty:
   - `r = rad.popleft()`, `d = dire.popleft()`.
   - If `r < d`: `rad.append(r + n)`.
   - Else: `dire.append(d + n)`.
3. Return `"Radiant"` if `rad` is non-empty else `"Dire"`.

---

### Visual Algorithm Walkthrough

```
senate = "RDD" (n = 3)
rad = [0], dire = [1, 2]

Round 1: r=0 < d=1 -> R bans D(1), R re-queues at 0+3=3.
         rad = [3], dire = [2]
Round 2: d=2 < r=3 -> D(2) bans R(3), D re-queues at 2+3=5.
         rad = [], dire = [5]
rad empty -> "Dire" wins!
```

---

### Solved Examples with Multiple Inputs

#### Example 1
- **Input:** `senate = "RD"`
- **Output:** `"Radiant"`

#### Example 2
- **Input:** `senate = "RDD"`
- **Output:** `"Dire"`

---

### Multi-Language Implementations

#### 1. Python 3 (Clean, Typed)
```python
from collections import deque

class Solution:
    def predictPartyVictory(self, senate: str) -> str:
        n = len(senate)
        rad: deque[int] = deque()
        dire: deque[int] = deque()
        for i, ch in enumerate(senate):
            if ch == "R":
                rad.append(i)
            else:
                dire.append(i)

        while rad and dire:
            r = rad.popleft()
            d = dire.popleft()
            if r < d:
                rad.append(r + n)
            else:
                dire.append(d + n)

        return "Radiant" if rad else "Dire"
```

#### 2. C++ (C++17 / STL)
```cpp
#include <queue>
#include <string>

class Solution {
public:
    std::string predictPartyVictory(const std::string& senate) {
        int n = static_cast<int>(senate.size());
        std::queue<int> rad, dire;
        for (int i = 0; i < n; ++i) {
            if (senate[i] == 'R') rad.push(i);
            else dire.push(i);
        }
        while (!rad.empty() && !dire.empty()) {
            int r = rad.front(); rad.pop();
            int d = dire.front(); dire.pop();
            if (r < d) rad.push(r + n);
            else dire.push(d + n);
        }
        return rad.empty() ? "Dire" : "Radiant";
    }
};
```

#### 3. Java (Modern, Typed)
```java
import java.util.ArrayDeque;
import java.util.Queue;

class Solution {
    public String predictPartyVictory(String senate) {
        int n = senate.length();
        Queue<Integer> rad = new ArrayDeque<>();
        Queue<Integer> dire = new ArrayDeque<>();
        for (int i = 0; i < n; i++) {
            if (senate.charAt(i) == 'R') rad.offer(i);
            else dire.offer(i);
        }
        while (!rad.isEmpty() && !dire.isEmpty()) {
            int r = rad.poll();
            int d = dire.poll();
            if (r < d) rad.offer(r + n);
            else dire.offer(d + n);
        }
        return rad.isEmpty() ? "Dire" : "Radiant";
    }
}
```

---

### Complexity Analysis

- **Time Complexity:** $O(N)$ — Each iteration eliminates one senator, so the loop runs at most $N$ times.
- **Space Complexity:** $O(N)$ — Queues hold at most $N$ indices total.

---

### Takeaway Pattern & Interview Traps

1. **Why `+ n` Works:** Appending `winner + n` preserves the exact cyclic round-robin order across rounds without needing a separate round counter.
