---
date: "2026-11-27"
type: leetcode-solution
category: "Queue"
folder: "05. Queue"
title: "LeetCode 933: Number of Recent Calls"
tags:
  - leetcode
  - coding
  - queue
  - design
  - sliding-window
  - google
  - amazon
---

# LeetCode 933: Number of Recent Calls

**Target Companies:** Google, Amazon, Apple, Bloomberg  
**Difficulty:** Easy  
**Topic:** Time-Windowed FIFO Queue

---

### Problem Statement

You have a `RecentCounter` class which counts the number of recent requests within a certain time frame.

Implement the `RecentCounter` class:
- `RecentCounter()` Initializes the counter with zero recent requests.
- `int ping(int t)` Adds a new request at time `t` (in milliseconds), and returns the number of requests that has happened in the past `3000` milliseconds (including the new request), i.e. within `[t - 3000, t]`.

It is guaranteed that every call to `ping` uses a strictly larger value of `t` than the previous call.

---

### Input & Output Formats & Constraints

- **Input:** `t: int` (strictly increasing)
- **Output:** `int`
- **Constraints:**
  - $1 \le t \le 10^9$
  - At most $10^4$ calls will be made to `ping`.

---

### Key Idea & Intuition

Since `t` is strictly increasing, timestamps enter in chronological order. Store them in a FIFO queue: on each `ping(t)`, push `t` and pop any timestamps from the front that are `< t - 3000`. The queue size is the answer.

---

### Solution Approach (Step-by-Step)

1. Initialize `self.q = deque()`.
2. In `ping(t)`:
   - `self.q.append(t)`
   - While `self.q[0] < t - 3000`: `self.q.popleft()`.
   - Return `len(self.q)`.

---

### Visual Algorithm Walkthrough

```
ping(1)    -> q=[1]           -> 1
ping(100)  -> q=[1, 100]      -> 2
ping(3001) -> q=[1, 100, 3001]-> 3  (1 >= 3001 - 3000 = 1)
ping(3002) -> pop 1 (< 2)     -> q=[100, 3001, 3002] -> 3
```

---

### Solved Examples with Multiple Inputs

#### Example 1
- **Calls:** `ping(1), ping(100), ping(3001), ping(3002)`
- **Outputs:** `[1, 2, 3, 3]`

---

### Multi-Language Implementations

#### 1. Python 3 (Clean, Typed)
```python
from collections import deque

class RecentCounter:
    def __init__(self) -> None:
        self.q: deque[int] = deque()

    def ping(self, t: int) -> int:
        self.q.append(t)
        while self.q[0] < t - 3000:
            self.q.popleft()
        return len(self.q)
```

#### 2. C++ (C++17 / STL)
```cpp
#include <queue>

class RecentCounter {
    std::queue<int> q_;
public:
    RecentCounter() = default;

    int ping(int t) {
        q_.push(t);
        while (q_.front() < t - 3000) {
            q_.pop();
        }
        return static_cast<int>(q_.size());
    }
};
```

#### 3. Java (Modern, Typed)
```java
import java.util.ArrayDeque;
import java.util.Queue;

class RecentCounter {
    private final Queue<Integer> q = new ArrayDeque<>();

    public int ping(int t) {
        q.offer(t);
        while (q.peek() < t - 3000) {
            q.poll();
        }
        return q.size();
    }
}
```

---

### Complexity Analysis

- **Time Complexity:** $O(1)$ amortized per `ping` — Each timestamp is pushed once and popped at most once.
- **Space Complexity:** $O(W)$ where $W \le 3001$ is the maximum number of pings in any 3000ms window.

---

### Takeaway Pattern & Interview Traps

1. **System Design Connection:** This is the single-bucket sliding-window log foundation for rate limiters and `LC 362: Design Hit Counter` (where multiple hits can share the same timestamp).
