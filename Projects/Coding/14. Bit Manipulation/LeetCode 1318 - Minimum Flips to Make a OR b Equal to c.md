---
date: "2026-11-27"
type: leetcode-solution
category: "Bit Manipulation"
folder: "14. Bit Manipulation"
title: "LeetCode 1318: Minimum Flips to Make a OR b Equal to c"
tags:
  - leetcode
  - coding
  - bit-manipulation
  - greedy
  - google
  - amazon
---

# LeetCode 1318: Minimum Flips to Make a OR b Equal to c

**Target Companies:** Google, Amazon, Microsoft  
**Difficulty:** Medium  
**Topic:** Bit-by-Bit Truth Table Analysis

---

### Problem Statement

Given 3 positives numbers `a`, `b` and `c`. Return the minimum flips required in some bits of `a` and `b` to make `(a OR b == c)` (bitwise OR operation).
Flip operation consists of change **any** single bit `1` to `0` or change the bit `0` to `1` in their binary representation.

---

### Input & Output Formats & Constraints

- **Input:** `a: int`, `b: int`, `c: int`
- **Output:** `int`
- **Constraints:**
  - $1 \le a, b, c \le 10^9$

---

### Key Idea & Intuition

Each bit position $i \in [0, 30]$ is **independent**:
- Let `bit_a = (a >> i) & 1`, `bit_b = (b >> i) & 1`, `bit_c = (c >> i) & 1`.
- If `bit_c == 1`: we need `(bit_a | bit_b) == 1`. If both are `0`, `1` flip suffices; otherwise `0` flips.
- If `bit_c == 0`: we need both `bit_a == 0` AND `bit_b == 0`. Cost is `bit_a + bit_b` flips (`0`, `1`, or `2`).

---

### Solution Approach (Step-by-Step)

1. Initialize `flips = 0`.
2. While `a > 0 or b > 0 or c > 0`:
   - Extract LSBs: `ba = a & 1`, `bb = b & 1`, `bc = c & 1`.
   - If `bc == 1`: if `ba == 0 and bb == 0`: `flips += 1`.
   - Else (`bc == 0`): `flips += ba + bb`.
   - Right-shift `a >>= 1`, `b >>= 1`, `c >>= 1`.
3. Return `flips`.

---

### Visual Algorithm Walkthrough

```
a = 2 (0010), b = 6 (0110), c = 5 (0101)
bit 0: ba=0, bb=0, bc=1 -> +1 flip
bit 1: ba=1, bb=1, bc=0 -> +2 flips
bit 2: ba=0, bb=1, bc=1 -> +0 flips
Total = 3 flips
```

---

### Solved Examples with Multiple Inputs

#### Example 1
- **Input:** `a = 2, b = 6, c = 5`
- **Output:** `3`

#### Example 2
- **Input:** `a = 4, b = 2, c = 7`
- **Output:** `1`

---

### Multi-Language Implementations

#### 1. Python 3 (Clean, Typed)
```python
class Solution:
    def minFlips(self, a: int, b: int, c: int) -> int:
        flips = 0
        while a or b or c:
            if c & 1:
                if (a & 1) == 0 and (b & 1) == 0:
                    flips += 1
            else:
                flips += (a & 1) + (b & 1)
            a >>= 1
            b >>= 1
            c >>= 1
        return flips
```

#### 2. C++ (C++17 / STL)
```cpp
class Solution {
public:
    int minFlips(int a, int b, int c) {
        int flips = 0;
        while (a || b || c) {
            if (c & 1) {
                if ((a & 1) == 0 && (b & 1) == 0) ++flips;
            } else {
                flips += (a & 1) + (b & 1);
            }
            a >>= 1;
            b >>= 1;
            c >>= 1;
        }
        return flips;
    }
};
```

#### 3. Java (Modern, Typed)
```java
class Solution {
    public int minFlips(int a, int b, int c) {
        int flips = 0;
        while (a != 0 || b != 0 || c != 0) {
            if ((c & 1) == 1) {
                if ((a & 1) == 0 && (b & 1) == 0) flips++;
            } else {
                flips += (a & 1) + (b & 1);
            }
            a >>= 1;
            b >>= 1;
            c >>= 1;
        }
        return flips;
    }
}
```

---

### Complexity Analysis

- **Time Complexity:** $O(\log(\max(a, b, c)))$ — At most 30 iterations.
- **Space Complexity:** $O(1)$.

---

### Takeaway Pattern & Interview Traps

1. **Popcount Shortcut:** Notice `(a | b) ^ c` identifies every mismatched bit, and `a & b & ~c` identifies the bits where *both* `a` and `b` are `1` when `c` is `0` (requiring a 2nd flip)! So `popcount((a | b) ^ c) + popcount(a & b & ~c)` solves it in 2 CPU instructions!
