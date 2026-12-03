---
date: "2026-11-27"
type: leetcode-solution
category: "Stack"
folder: "04. Stack"
title: "LeetCode 224: Basic Calculator"
tags:
  - leetcode
  - coding
  - stack
  - math
  - google
  - meta
---

# LeetCode 224: Basic Calculator

**Target Companies:** Google, Meta, Amazon, DoorDash  
**Difficulty:** Hard  
**Topic:** Expression Evaluation with Parenthesis Sign Stack

---

### Problem Statement

Given a string `s` representing a valid expression, implement a basic calculator to evaluate it, and return *the result of the evaluation*.

Note: You are **not** allowed to use any built-in function which evaluates strings as mathematical expressions, such as `eval()`.

---

### Input & Output Formats & Constraints

- **Input:** `s: str`
- **Output:** `int`
- **Constraints:**
  - $1 \le s.\text{length} \le 3 \times 10^5$
  - `s` consists of digits, `'+'`, `'-'`, `'('`, `')'`, and `' '`.
  - `'-'` can be used as a unary operation (e.g., `"-1"` and `"-(2 + 3)"` are valid).
  - Every number and running calculation fits in a signed 32-bit integer.

---

### Key Idea & Intuition

Because there is no `*` or `/`, every `+` and `-` simply flips or preserves the sign of the next term!
When we encounter `'('`, we push the current `(res, sign)` onto a stack and reset `res = 0, sign = 1` for the sub-expression inside parentheses. When we hit `')'`, we finish the sub-expression, multiply by the saved `sign`, and add to the saved `res`.

---

### Solution Approach (Step-by-Step)

1. Maintain `res = 0`, `num = 0`, `sign = 1`, `stack = []`.
2. Iterate `ch` in `s`:
   - If `ch.isdigit()`: `num = num * 10 + int(ch)`.
   - If `ch in "+-"`: `res += sign * num`, `num = 0`, `sign = 1 if ch == '+' else -1`.
   - If `ch == '('`: `stack.append(res); stack.append(sign)`, reset `res = 0, sign = 1`.
   - If `ch == ')'`: `res += sign * num; num = 0`, then `res *= stack.pop()`, `res += stack.pop()`.
3. Return `res + sign * num`.

---

### Visual Algorithm Walkthrough

```
s = "(1+(4+5+2)-3)+(6+8)"
'(' -> push(0, +1), res=0, sign=1
'1' -> num=1
'+' -> res=1, num=0, sign=1
'(' -> push(1, +1), res=0, sign=1
'4+5+2' -> res=11
')' -> res = 11 * (+1) + 1 = 12
'-3' -> res = 12 - 3 = 9
')' -> res = 9 * (+1) + 0 = 9
'+(6+8)' -> res = 9 + 14 = 23
```

---

### Solved Examples with Multiple Inputs

#### Example 1: Unary Negation
- **Input:** `s = "-(2 + 3)"`
- **Output:** `-5`

#### Example 2: Spaces & Multi-Digit
- **Input:** `s = " 2-1 + 2 "`
- **Output:** `3`

---

### Multi-Language Implementations

#### 1. Python 3 (Clean, Typed)
```python
class Solution:
    def calculate(self, s: str) -> int:
        res = 0
        num = 0
        sign = 1
        stack: list[int] = []

        for ch in s:
            if ch.isdigit():
                num = num * 10 + int(ch)
            elif ch == "+":
                res += sign * num
                num = 0
                sign = 1
            elif ch == "-":
                res += sign * num
                num = 0
                sign = -1
            elif ch == "(":
                stack.append(res)
                stack.append(sign)
                res = 0
                sign = 1
            elif ch == ")":
                res += sign * num
                num = 0
                res *= stack.pop()
                res += stack.pop()

        return res + sign * num
```

#### 2. C++ (C++17 / STL)
```cpp
#include <cctype>
#include <stack>
#include <string>

class Solution {
public:
    int calculate(const std::string& s) {
        long long res = 0, num = 0;
        int sign = 1;
        std::stack<long long> st;

        for (char ch : s) {
            if (std::isdigit(static_cast<unsigned char>(ch))) {
                num = num * 10 + (ch - '0');
            } else if (ch == '+' || ch == '-') {
                res += sign * num;
                num = 0;
                sign = (ch == '+') ? 1 : -1;
            } else if (ch == '(') {
                st.push(res);
                st.push(sign);
                res = 0;
                sign = 1;
            } else if (ch == ')') {
                res += sign * num;
                num = 0;
                res *= st.top(); st.pop();
                res += st.top(); st.pop();
            }
        }
        return static_cast<int>(res + sign * num);
    }
};
```

#### 3. Java (Modern, Typed)
```java
import java.util.ArrayDeque;
import java.util.Deque;

class Solution {
    public int calculate(String s) {
        long res = 0, num = 0;
        int sign = 1;
        Deque<Long> stack = new ArrayDeque<>();

        for (int i = 0; i < s.length(); i++) {
            char ch = s.charAt(i);
            if (Character.isDigit(ch)) {
                num = num * 10 + (ch - '0');
            } else if (ch == '+' || ch == '-') {
                res += sign * num;
                num = 0;
                sign = (ch == '+') ? 1 : -1;
            } else if (ch == '(') {
                stack.push(res);
                stack.push((long) sign);
                res = 0;
                sign = 1;
            } else if (ch == ')') {
                res += sign * num;
                num = 0;
                res *= stack.pop();
                res += stack.pop();
            }
        }
        return (int) (res + sign * num);
    }
}
```

---

### Complexity Analysis

- **Time Complexity:** $O(N)$ — Single pass through `s`.
- **Space Complexity:** $O(N)$ — Stack depth proportional to parenthesis nesting.

---

### Takeaway Pattern & Interview Traps

1. **Trailing Number:** Always add `sign * num` at the very end (`return res + sign * num`) in case the expression ends with a digit rather than `')'`.
2. **Basic Calculator III (`+ - * / ( )`):** Can be solved cleanly by combining `LC 227`'s operator-precedence stack with recursion on `'(' ... ')'`.
