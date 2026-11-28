---
date: "2026-11-27"
type: leetcode-solution
category: "Sliding Window"
folder: "03. Sliding Window"
title: "LeetCode 159: Longest Substring with At Most Two Distinct Characters"
tags:
  - leetcode
  - coding
  - sliding-window
  - hash-table
  - google
  - amazon
---

# LeetCode 159: Longest Substring with At Most Two Distinct Characters

**Target Companies:** Google, Amazon, Meta  
**Difficulty:** Medium  
**Topic:** Fixed-Threshold Dynamic Sliding Window

---

### Problem Statement

Given a string `s`, return *the length of the longest substring that contains at most **two distinct characters***.

---

### Input & Output Formats & Constraints

- **Input:** `s: str`
- **Output:** `int`
- **Constraints:**
  - $1 \le s.\text{length} \le 10^5$
  - `s` consists of English letters.

---

### Key Idea & Intuition

This is the $K = 2$ specialization of `LC 340` (and the string analog of `LC 904: Fruit Into Baskets`). Maintain a window `[left, right]` with a frequency map `counts`. Whenever `len(counts) > 2`, advance `left` and decrement/erase until `len(counts) <= 2`.

---

### Solution Approach (Step-by-Step)

1. Initialize `left = 0`, `best = 0`, `counts = {}`.
2. For `right, ch` in `enumerate(s)`:
   - Increment `counts[ch]`.
   - While `len(counts) > 2`: decrement `counts[s[left]]`, erase if `0`, increment `left`.
   - Update `best = max(best, right - left + 1)`.
3. Return `best`.

---

### Visual Algorithm Walkthrough

```
s = "ccaabbb"
right=0..4 ("ccaab"): {'c':2,'a':2,'b':1} -> shrink past 'c's -> left=2 ("aab"), best=3
right=5..6 ("aabbb"): {'a':2,'b':3} -> window [2..6], len=5 ("aabbb")
Output: 5
```

---

### Solved Examples with Multiple Inputs

#### Example 1
- **Input:** `s = "eceba"`
- **Output:** `3` (`"ece"`)

#### Example 2
- **Input:** `s = "ccaabbb"`
- **Output:** `5` (`"aabbb"`)

---

### Multi-Language Implementations

#### 1. Python 3 (Clean, Typed)
```python
from collections import defaultdict

class Solution:
    def lengthOfLongestSubstringTwoDistinct(self, s: str) -> int:
        counts: dict[str, int] = defaultdict(int)
        left = 0
        best = 0
        for right, ch in enumerate(s):
            counts[ch] += 1
            while len(counts) > 2:
                left_ch = s[left]
                counts[left_ch] -= 1
                if counts[left_ch] == 0:
                    del counts[left_ch]
                left += 1
            best = max(best, right - left + 1)
        return best
```

#### 2. C++ (C++17 / STL)
```cpp
#include <algorithm>
#include <string>
#include <unordered_map>

class Solution {
public:
    int lengthOfLongestSubstringTwoDistinct(const std::string& s) {
        std::unordered_map<char, int> counts;
        int left = 0, best = 0;
        for (int right = 0; right < static_cast<int>(s.size()); ++right) {
            ++counts[s[right]];
            while (counts.size() > 2) {
                if (--counts[s[left]] == 0) {
                    counts.erase(s[left]);
                }
                ++left;
            }
            best = std::max(best, right - left + 1);
        }
        return best;
    }
};
```

#### 3. Java (Modern, Typed)
```java
import java.util.HashMap;
import java.util.Map;

class Solution {
    public int lengthOfLongestSubstringTwoDistinct(String s) {
        Map<Character, Integer> counts = new HashMap<>();
        int left = 0, best = 0;
        for (int right = 0; right < s.length(); right++) {
            char ch = s.charAt(right);
            counts.put(ch, counts.getOrDefault(ch, 0) + 1);
            while (counts.size() > 2) {
                char leftCh = s.charAt(left);
                int cnt = counts.get(leftCh) - 1;
                if (cnt == 0) counts.remove(leftCh);
                else counts.put(leftCh, cnt);
                left++;
            }
            best = Math.max(best, right - left + 1);
        }
        return best;
    }
}
```

---

### Complexity Analysis

- **Time Complexity:** $O(N)$ — Linear two-pointer scan.
- **Space Complexity:** $O(1)$ — At most 3 distinct characters in the map at any instant.

---

### Takeaway Pattern & Interview Traps

1. **Generalization:** Always be ready to generalize this to `K` distinct (`LC 340`) or "exactly `K` distinct" (`atMost(K) - atMost(K-1)`, `LC 992`).
