---
date: "2026-11-27"
type: leetcode-solution
category: "Dynamic Programming"
folder: "12. Dynamic Programming"
title: "LeetCode 647: Palindromic Substrings"
tags:
  - leetcode
  - coding
  - dynamic-programming
  - two-pointers
  - string
  - meta
  - google
---

# LeetCode 647: Palindromic Substrings

**Target Companies:** Meta, Google, Amazon, LinkedIn  
**Difficulty:** Medium  
**Topic:** Expand Around Center (O(1) Space DP)

---

### Problem Statement

Given a string `s`, return *the number of **palindromic substrings** in it*.

A string is a **palindrome** when it reads the same backward as forward. A **substring** is a contiguous sequence of characters within the string.

---

### Input & Output Formats & Constraints

- **Input:** `s: str`
- **Output:** `int`
- **Constraints:**
  - $1 \le s.\text{length} \le 1000$
  - `s` consists of lowercase English letters.

---

### Key Idea & Intuition

Every palindrome expands symmetrically from a center:
- **Odd-length** palindromes center at index `i` (`l = i, r = i`).
- **Even-length** palindromes center between `i` and `i + 1` (`l = i, r = i + 1`).
Expanding outward while `s[l] == s[r]` counts all palindromes in $O(N^2)$ time and **$O(1)$ space** (beating $O(N^2)$ table DP in memory).

---

### Solution Approach (Step-by-Step)

1. Define `expand(l, r)`: while `l >= 0 and r < len(s) and s[l] == s[r]`, increment `count`, `l -= 1`, `r += 1`.
2. For each `i` in `0 .. n - 1`:
   - `total += expand(i, i) + expand(i, i + 1)`
3. Return `total`.

---

### Visual Algorithm Walkthrough

```
s = "aaa"
i=0: odd ("a") -> 1, even ("aa") -> 1
i=1: odd ("a", "aaa") -> 2, even ("aa") -> 1
i=2: odd ("a") -> 1, even -> 0
Total = 6
```

Bottom-Up 2D Palindrome DP Table (`dp[i][j]` = is `s[i..j]` palindrome? for `s = "aaa"`):

| `i \ j` | `0` (`a`) | `1` (`a`) | `2` (`a`) |
|:---:|:---:|:---:|:---:|
| **`i=0` (`a`)** | `T` (`"a"`) | `T` (`"aa"`) | `T` (`"aaa"`) |
| **`i=1` (`a`)** | `-` | `T` (`"a"`) | `T` (`"aa"`) |
| **`i=2` (`a`)** | `-` | `-` | `T` (`"a"`) |

Count of `T` cells = **`6`**.

---

### Solved Examples with Multiple Inputs

#### Example 1
- **Input:** `s = "abc"`
- **Output:** `3` (`"a"`, `"b"`, `"c"`)

#### Example 2
- **Input:** `s = "aaa"`
- **Output:** `6`

---

### Multi-Language Implementations

#### 1. Python 3 (Clean, Typed)
```python
class Solution:
    def countSubstrings(self, s: str) -> int:
        n = len(s)

        def expand(left: int, right: int) -> int:
            cnt = 0
            while left >= 0 and right < n and s[left] == s[right]:
                cnt += 1
                left -= 1
                right += 1
            return cnt

        return sum(expand(i, i) + expand(i, i + 1) for i in range(n))
```

#### 2. C++ (C++17 / STL)
```cpp
#include <string>

class Solution {
    int expand(const std::string& s, int left, int right) {
        int cnt = 0, n = static_cast<int>(s.size());
        while (left >= 0 && right < n && s[left] == s[right]) {
            ++cnt;
            --left;
            ++right;
        }
        return cnt;
    }

public:
    int countSubstrings(const std::string& s) {
        int total = 0;
        for (int i = 0; i < static_cast<int>(s.size()); ++i) {
            total += expand(s, i, i) + expand(s, i, i + 1);
        }
        return total;
    }
};
```

#### 3. Java (Modern, Typed)
```java
class Solution {
    public int countSubstrings(String s) {
        int total = 0;
        for (int i = 0; i < s.length(); i++) {
            total += expand(s, i, i) + expand(s, i, i + 1);
        }
        return total;
    }

    private int expand(String s, int left, int right) {
        int cnt = 0;
        while (left >= 0 && right < s.length() && s.charAt(left) == s.charAt(right)) {
            cnt++;
            left--;
            right++;
        }
        return cnt;
    }
}
```

---

### Complexity Analysis

- **Time Complexity:** $O(N^2)$ — $2N - 1$ centers, each expanding at most $O(N)$.
- **Space Complexity:** $O(1)$.

---

### Takeaway Pattern & Interview Traps

1. **Same Pattern as `LC 5 (Longest Palindromic Substring)`:** Expand-around-center is cleaner and uses $O(1)$ space compared to 2D DP.
