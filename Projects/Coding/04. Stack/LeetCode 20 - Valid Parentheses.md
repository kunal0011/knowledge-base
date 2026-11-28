---
date: "2026-11-27"
type: leetcode-solution
category: "Stack"
folder: "04. Stack"
title: "LeetCode 20: Valid Parentheses"
tags:
  - leetcode
  - coding
  - stack
  - string
  - amazon
  - google
---

# LeetCode 20: Valid Parentheses

**Target Companies:** Amazon (#1 Stack Warm-up), Google, Meta, Microsoft, Apple  
**Difficulty:** Easy  
**Topic:** Bracket Matching Stack

---

### Problem Statement

Given a string `s` containing just the characters `'('`, `')'`, `'{'`, `'}'`, `'['` and `']'`, determine if the input string is valid.

An input string is valid if:
1. Open brackets must be closed by the same type of brackets.
2. Open brackets must be closed in the correct order.
3. Every close bracket has a corresponding open bracket of the same type.

---

### Input & Output Formats & Constraints

- **Input:** `s: str`
- **Output:** `bool`
- **Constraints:**
  - $1 \le s.\text{length} \le 10^4$
  - `s` consists of parentheses only `'()[]{}'`.

---

### Key Idea & Intuition

The most recently opened bracket must be the first one closed (LIFO). Use a stack: push opening brackets, and on a closing bracket verify the stack is non-empty and its top matches the expected opening bracket. At the end, the stack must be empty.

---

### Solution Approach (Step-by-Step)

1. Map each closing bracket to its opening bracket: `pairs = {')': '(', ']': '[', '}': '{'}`.
2. Initialize an empty `stack`.
3. For each `ch` in `s`:
   - If `ch` is a closing bracket (`ch in pairs`):
     - If `not stack` or `stack.pop() != pairs[ch]`, return `False`.
   - Else: `stack.append(ch)`.
4. Return `len(stack) == 0`.

---

### Visual Algorithm Walkthrough

```
s = "({[]})"
'(' -> stack: ['(']
'{' -> stack: ['(', '{']
'[' -> stack: ['(', '{', '[']
']' -> matches '[' -> stack: ['(', '{']
'}' -> matches '{' -> stack: ['(']
')' -> matches '(' -> stack: []
Empty stack -> True
```

---

### Solved Examples with Multiple Inputs

#### Example 1: Nested Valid
- **Input:** `s = "([])"`
- **Output:** `true`

#### Example 2: Mismatched Order
- **Input:** `s = "([)]"`
- **Output:** `false`

#### Example 3: Odd Length / Unclosed
- **Input:** `s = "("`
- **Output:** `false`

---

### Multi-Language Implementations

#### 1. Python 3 (Clean, Typed)
```python
class Solution:
    def isValid(self, s: str) -> bool:
        if len(s) % 2 == 1:
            return False
        pairs = {")": "(", "]": "[", "}": "{"}
        stack: list[str] = []
        for ch in s:
            if ch in pairs:
                if not stack or stack.pop() != pairs[ch]:
                    return False
            else:
                stack.append(ch)
        return not stack
```

#### 2. C++ (C++17 / STL)
```cpp
#include <stack>
#include <string>
#include <unordered_map>

class Solution {
public:
    bool isValid(const std::string& s) {
        if (s.size() % 2 == 1) return false;
        std::stack<char> st;
        for (char ch : s) {
            if (ch == '(' || ch == '[' || ch == '{') {
                st.push(ch);
            } else {
                if (st.empty()) return false;
                char top = st.top();
                st.pop();
                if ((ch == ')' && top != '(') ||
                    (ch == ']' && top != '[') ||
                    (ch == '}' && top != '{')) {
                    return false;
                }
            }
        }
        return st.empty();
    }
};
```

#### 3. Java (Modern, Typed)
```java
import java.util.ArrayDeque;
import java.util.Deque;

class Solution {
    public boolean isValid(String s) {
        if (s.length() % 2 == 1) return false;
        Deque<Character> stack = new ArrayDeque<>();
        for (int i = 0; i < s.length(); i++) {
            char ch = s.charAt(i);
            if (ch == '(') stack.push(')');
            else if (ch == '[') stack.push(']');
            else if (ch == '{') stack.push('}');
            else if (stack.isEmpty() || stack.pop() != ch) return false;
        }
        return stack.isEmpty();
    }
}
```

---

### Complexity Analysis

- **Time Complexity:** $O(N)$ — Single linear pass.
- **Space Complexity:** $O(N)$ — Worst-case stack holds $N$ opening brackets.

---

### Takeaway Pattern & Interview Traps

1. **Odd-Length Fast Path:** Any valid bracket string has even length; checking `len(s) % 2 == 1` rejects invalid inputs in $O(1)$.
2. **Don't Forget Empty Check:** Calling `stack.pop()` on `"]"` without checking `if not stack` causes a runtime exception.
