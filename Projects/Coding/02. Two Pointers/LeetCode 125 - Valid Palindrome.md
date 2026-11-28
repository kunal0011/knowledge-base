---
date: "2026-11-27"
type: leetcode-solution
category: "Two Pointers"
folder: "02. Two Pointers"
title: "LeetCode 125: Valid Palindrome"
tags:
  - leetcode
  - coding
  - two-pointers
  - string
  - meta
  - amazon
---

# LeetCode 125: Valid Palindrome

**Target Companies:** Meta (#1 Warm-up), Amazon, Apple, Microsoft  
**Difficulty:** Easy  
**Topic:** Inward-Converging Two Pointers

---

### Problem Statement

A phrase is a **palindrome** if, after converting all uppercase letters into lowercase letters and removing all non-alphanumeric characters, it reads the same forward and backward. Alphanumeric characters include letters and numbers.

Given a string `s`, return `true` *if it is a **palindrome**, or `false` otherwise*.

---

### Input & Output Formats & Constraints

- **Input:** `s: str`
- **Output:** `bool`
- **Constraints:**
  - $1 \le s.\text{length} \le 2 \times 10^5$
  - `s` consists only of printable ASCII characters.

---

### Key Idea & Intuition

Building a filtered string takes $O(N)$ extra space. Instead, use two pointers `left = 0` and `right = len(s) - 1` moving inward, skipping any non-alphanumeric characters and comparing `s[left].lower() == s[right].lower()` in $O(1)$ space.

---

### Solution Approach (Step-by-Step)

1. Set `left = 0`, `right = len(s) - 1`.
2. While `left < right`:
   - Advance `left` while `left < right` and `not s[left].isalnum()`.
   - Decrement `right` while `left < right` and `not s[right].isalnum()`.
   - If `s[left].lower() != s[right].lower()`, return `False`.
   - Move both inward: `left += 1`, `right -= 1`.
3. Return `True`.

---

### Visual Algorithm Walkthrough

```
s = "A man, a plan, a canal: Panama"
     L                            R   'a' == 'a' -> match
      L                          R    skip ' '
       L                        R     'm' == 'm' -> match
...
Pointers cross -> True
```

---

### Solved Examples with Multiple Inputs

#### Example 1: Punctuation & Mixed Case
- **Input:** `s = "A man, a plan, a canal: Panama"`
- **Output:** `true`

#### Example 2: Non-Palindrome
- **Input:** `s = "race a car"`
- **Output:** `false` (`'e' != 'a'`)

---

### Multi-Language Implementations

#### 1. Python 3 (Clean, Typed)
```python
class Solution:
    def isPalindrome(self, s: str) -> bool:
        left, right = 0, len(s) - 1
        while left < right:
            while left < right and not s[left].isalnum():
                left += 1
            while left < right and not s[right].isalnum():
                right -= 1
            if s[left].lower() != s[right].lower():
                return False
            left += 1
            right -= 1
        return True
```

#### 2. C++ (C++17 / STL)
```cpp
#include <cctype>
#include <string>

class Solution {
public:
    bool isPalindrome(const std::string& s) {
        int left = 0, right = static_cast<int>(s.size()) - 1;
        while (left < right) {
            while (left < right && !std::isalnum(static_cast<unsigned char>(s[left]))) ++left;
            while (left < right && !std::isalnum(static_cast<unsigned char>(s[right]))) --right;
            if (std::tolower(static_cast<unsigned char>(s[left])) !=
                std::tolower(static_cast<unsigned char>(s[right]))) {
                return false;
            }
            ++left;
            --right;
        }
        return true;
    }
};
```

#### 3. Java (Modern, Typed)
```java
class Solution {
    public boolean isPalindrome(String s) {
        int left = 0, right = s.length() - 1;
        while (left < right) {
            while (left < right && !Character.isLetterOrDigit(s.charAt(left))) left++;
            while (left < right && !Character.isLetterOrDigit(s.charAt(right))) right--;
            if (Character.toLowerCase(s.charAt(left)) != Character.toLowerCase(s.charAt(right))) {
                return false;
            }
            left++;
            right--;
        }
        return true;
    }
}
```

---

### Complexity Analysis

- **Time Complexity:** $O(N)$ — Each character is visited at most once.
- **Space Complexity:** $O(1)$ — No auxiliary string allocation.

---

### Takeaway Pattern & Interview Traps

1. **Digits Count as Alphanumeric:** Never use `isalpha()`; `"0P"` must return `False`, so always use `isalnum()` / `isLetterOrDigit()`.
2. **C++ `unsigned char` Cast:** Passing negative `char` values to `std::isalnum` or `std::tolower` is Undefined Behavior in C++; always cast to `unsigned char`.
