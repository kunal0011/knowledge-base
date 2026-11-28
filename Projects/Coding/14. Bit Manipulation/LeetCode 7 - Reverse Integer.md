---
date: "2026-11-27"
type: leetcode-solution
category: "Bit Manipulation"
folder: "14. Bit Manipulation"
title: "LeetCode 7: Reverse Integer"
tags:
  - leetcode
  - coding
  - bit-manipulation
  - math
  - amazon
  - apple
---

# LeetCode 7: Reverse Integer

**Target Companies:** Amazon, Apple, Meta, Adobe  
**Difficulty:** Medium  
**Topic:** 32-Bit Signed Overflow-Safe Digit Reversal

---

### Problem Statement

Given a signed 32-bit integer `x`, return `x` with its digits reversed. If reversing `x` causes the value to go outside the signed 32-bit integer range $[-2^{31}, 2^{31} - 1]$, then return `0`.

**Assume the environment does not allow you to store 64-bit integers (signed or unsigned).**

---

### Input & Output Formats & Constraints

- **Input:** `x: int`
- **Output:** `int`
- **Constraints:**
  - $-2^{31} \le x \le 2^{31} - 1$ (`INT_MIN = -2147483648`, `INT_MAX = 2147483647`)

---

### Key Idea & Intuition

Pop digits from `x` (`digit = x % 10`, `x //= 10`) and push onto `rev` (`rev = rev * 10 + digit`).
To detect 32-bit overflow **before** it happens (without 64-bit integers):
- Positive overflow: `rev > INT_MAX // 10` or `(rev == INT_MAX // 10 and digit > 7)`.
- Negative overflow: `rev < INT_MIN // 10` or `(rev == INT_MIN // 10 and digit < -8)`.
In Python, `%` and `//` floor toward $-\infty$ for negative numbers, so use `sign = -1 if x < 0 else 1` and work on `abs(x)`!

---

### Solution Approach (Step-by-Step)

1. Handle sign cleanly (or C++/Java truncation-toward-zero).
2. Loop while `x != 0`:
   - Extract last digit `d`.
   - Check pre-multiplication overflow bounds against `214748364` (`INT_MAX // 10`).
   - Update `rev = rev * 10 + d`.
3. Return `rev`.

---

### Visual Algorithm Walkthrough

```
x = 123
step 1: d=3, rev=3,  x=12
step 2: d=2, rev=32, x=1
step 3: d=1, rev=321, x=0
Output: 321
```

---

### Solved Examples with Multiple Inputs

#### Example 1
- **Input:** `x = -123`
- **Output:** `-321`

#### Example 2: 32-Bit Overflow
- **Input:** `x = 1534236469`
- **Output:** `0`

---

### Multi-Language Implementations

#### 1. Python 3 (Clean, Typed)
```python
class Solution:
    def reverse(self, x: int) -> int:
        INT_MAX = 2**31 - 1
        sign = -1 if x < 0 else 1
        x = abs(x)
        rev = 0
        limit = INT_MAX // 10

        while x != 0:
            digit = x % 10
            x //= 10
            if rev > limit or (rev == limit and digit > (7 if sign == 1 else 8)):
                return 0
            rev = rev * 10 + digit

        return sign * rev
```

#### 2. C++ (C++17 / STL)
```cpp
#include <climits>

class Solution {
public:
    int reverse(int x) {
        int rev = 0;
        while (x != 0) {
            int digit = x % 10;
            x /= 10;
            if (rev > INT_MAX / 10 || (rev == INT_MAX / 10 && digit > 7)) return 0;
            if (rev < INT_MIN / 10 || (rev == INT_MIN / 10 && digit < -8)) return 0;
            rev = rev * 10 + digit;
        }
        return rev;
    }
};
```

#### 3. Java (Modern, Typed)
```java
class Solution {
    public int reverse(int x) {
        int rev = 0;
        while (x != 0) {
            int digit = x % 10;
            x /= 10;
            if (rev > Integer.MAX_VALUE / 10 || (rev == Integer.MAX_VALUE / 10 && digit > 7)) return 0;
            if (rev < Integer.MIN_VALUE / 10 || (rev == Integer.MIN_VALUE / 10 && digit < -8)) return 0;
            rev = rev * 10 + digit;
        }
        return rev;
    }
}
```

---

### Complexity Analysis

- **Time Complexity:** $O(\log_{10} |x|)$ — At most 10 iterations for a 32-bit integer.
- **Space Complexity:** $O(1)$.

---

### Takeaway Pattern & Interview Traps

1. **Python Negative Modulo Trap:** `-123 % 10 == 7` and `-123 // 10 == -13` in Python! Converting to `abs(x)` with an explicit `sign` avoids this classic Python bug.
