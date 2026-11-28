---
date: "2026-11-27"
type: leetcode-solution
category: "Stack"
folder: "04. Stack"
title: "LeetCode 735: Asteroid Collision"
tags:
  - leetcode
  - coding
  - stack
  - simulation
  - meta
  - amazon
---

# LeetCode 735: Asteroid Collision

**Target Companies:** Meta, Amazon, DoorDash, Google  
**Difficulty:** Medium  
**Topic:** Collision Simulation Stack

---

### Problem Statement

We are given an array `asteroids` of integers representing asteroids in a row. For each asteroid, the absolute value represents its size, and the sign represents its direction (positive meaning right, negative meaning left). Each asteroid moves at the same speed.

Find out the state of the asteroids after all collisions. If two asteroids meet, the smaller one will explode. If both are the same size, both will explode. Two asteroids moving in the same direction will never meet.

---

### Input & Output Formats & Constraints

- **Input:** `asteroids: List[int]`
- **Output:** `List[int]`
- **Constraints:**
  - $2 \le \text{asteroids.length} \le 10^4$
  - $-1000 \le \text{asteroids}[i] \le 1000$, $\text{asteroids}[i] \ne 0$

---

### Key Idea & Intuition

A collision **only** happens when the stack's top is moving right (`stack[-1] > 0`) and the incoming asteroid is moving left (`ast < 0`).
Notice `[-5, 10]` does **not** collide because `-5` moves left and `10` moves right!

---

### Solution Approach (Step-by-Step)

1. Initialize `stack = []`.
2. For each `ast` in `asteroids`:
   - `alive = True`
   - While `alive and ast < 0 and stack and stack[-1] > 0`:
     - If `stack[-1] < -ast`: `stack.pop()` (top explodes, `ast` keeps moving left).
     - Elif `stack[-1] == -ast`: `stack.pop(); alive = False` (both explode).
     - Else: `alive = False` (`ast` explodes).
   - If `alive`: `stack.append(ast)`.
3. Return `stack`.

---

### Visual Algorithm Walkthrough

```
asteroids = [10, 2, -5]
10 -> stack: [10]
2  -> stack: [10, 2]
-5 -> collides with 2 (|-5| > 2 -> pop 2)
      collides with 10 (|-5| < 10 -> -5 explodes)
Result: [10]
```

---

### Solved Examples with Multiple Inputs

#### Example 1: Mutual Destruction
- **Input:** `[8, -8]`
- **Output:** `[]`

#### Example 2: Moving Apart (No Collision)
- **Input:** `[-2, -1, 1, 2]`
- **Output:** `[-2, -1, 1, 2]`

---

### Multi-Language Implementations

#### 1. Python 3 (Clean, Typed)
```python
from typing import List

class Solution:
    def asteroidCollision(self, asteroids: List[int]) -> List[int]:
        stack: List[int] = []
        for ast in asteroids:
            alive = True
            while alive and ast < 0 and stack and stack[-1] > 0:
                if stack[-1] < -ast:
                    stack.pop()
                elif stack[-1] == -ast:
                    stack.pop()
                    alive = False
                else:
                    alive = False
            if alive:
                stack.append(ast)
        return stack
```

#### 2. C++ (C++17 / STL)
```cpp
#include <vector>

class Solution {
public:
    std::vector<int> asteroidCollision(const std::vector<int>& asteroids) {
        std::vector<int> st;
        for (int ast : asteroids) {
            bool alive = true;
            while (alive && ast < 0 && !st.empty() && st.back() > 0) {
                if (st.back() < -ast) {
                    st.pop_back();
                } else if (st.back() == -ast) {
                    st.pop_back();
                    alive = false;
                } else {
                    alive = false;
                }
            }
            if (alive) st.push_back(ast);
        }
        return st;
    }
};
```

#### 3. Java (Modern, Typed)
```java
import java.util.ArrayDeque;
import java.util.Deque;

class Solution {
    public int[] asteroidCollision(int[] asteroids) {
        Deque<Integer> stack = new ArrayDeque<>();
        for (int ast : asteroids) {
            boolean alive = true;
            while (alive && ast < 0 && !stack.isEmpty() && stack.peek() > 0) {
                int top = stack.peek();
                if (top < -ast) {
                    stack.pop();
                } else if (top == -ast) {
                    stack.pop();
                    alive = false;
                } else {
                    alive = false;
                }
            }
            if (alive) stack.push(ast);
        }
        int[] res = new int[stack.size()];
        for (int i = res.length - 1; i >= 0; i--) {
            res[i] = stack.pop();
        }
        return res;
    }
}
```

---

### Complexity Analysis

- **Time Complexity:** $O(N)$ — Each asteroid is pushed and popped at most once.
- **Space Complexity:** $O(N)$ — Stack space.

---

### Takeaway Pattern & Interview Traps

1. **Direction Asymmetry:** Only `stack.top() > 0` followed by `ast < 0` collides. Never collide `stack.top() < 0` with `ast > 0`.
