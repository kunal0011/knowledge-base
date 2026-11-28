---
date: "2026-11-27"
type: leetcode-solution
category: "Sliding Window"
folder: "03. Sliding Window"
title: "LeetCode 340: Longest Substring with At Most K Distinct Characters"
tags:
  - leetcode
  - coding
  - sliding-window
  - hash-table
  - google
  - meta
---

# LeetCode 340: Longest Substring with At Most K Distinct Characters

**Target Companies:** Google, Meta, Amazon, Uber  
**Difficulty:** Medium  
**Topic:** Dynamic Sliding Window with Character Frequency Map

---

### Problem Statement

Given a string `s` and an integer `k`, return *the length of the longest substring of `s` that contains at most `k` distinct characters*.

---

### Input & Output Formats & Constraints

- **Input:** `s: str`, `k: int`
- **Output:** `int`
- **Constraints:**
  - $1 \le s.\text{length} \le 5 \times 10^4$
  - $0 \le k \le 50$

---

### Key Idea & Intuition

Maintain a dynamic sliding window `[left, right]` and a frequency map `counts` of characters inside the window.
Whenever `len(counts) > k`, shrink from `left` until `len(counts) <= k`, deleting characters whose count drops to `0`.

---

### Solution Approach (Step-by-Step)

1. If `k == 0`: return `0`.
2. Initialize `left = 0`, `best = 0`, `counts = {}`.
3. For `right, ch` in `enumerate(s)`:
   - `counts[ch] = counts.get(ch, 0) + 1`
   - While `len(counts) > k`:
     - `left_ch = s[left]`
     - `counts[left_ch] -= 1`
     - If `counts[left_ch] == 0`: `del counts[left_ch]`
     - `left += 1`
   - `best = max(best, right - left + 1)`
4. Return `best`.

---

### Visual Algorithm Walkthrough

```
s = "eceba", k = 2
right=0 ('e'): counts={'e':1}, len=1 -> best=1
right=1 ('c'): counts={'e':1,'c':1}, len=2 -> best=2
right=2 ('e'): counts={'e':2,'c':1}, len=2 -> best=3 ("ece")
right=3 ('b'): counts={'e':2,'c':1,'b':1}, len=3 > 2 -> shrink left:
  pop 'e' -> {'e':1,'c':1,'b':1}
  pop 'c' -> {'e':1,'b':1}, left=2 -> best=3
right=4 ('a'): shrink to "ba" -> best=3
```

---

### Solved Examples with Multiple Inputs

#### Example 1: Standard
- **Input:** `s = "eceba", k = 2`
- **Output:** `3` (`"ece"`)

#### Example 2: `k = 0`
- **Input:** `s = "aa", k = 0`
- **Output:** `0`

---

### Multi-Language Implementations

#### 1. Python 3 (Clean, Typed)
```python
from collections import defaultdict

class Solution:
    def lengthOfLongestSubstringKDistinct(self, s: str, k: int) -> int:
        if k == 0:
            return 0
        counts: dict[str, int] = defaultdict(int)
        left = 0
        best = 0
        for right, ch in enumerate(s):
            counts[ch] += 1
            while len(counts) > k:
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
    int lengthOfLongestSubstringKDistinct(const std::string& s, int k) {
        if (k == 0) return 0;
        std::unordered_map<char, int> counts;
        int left = 0, best = 0;
        for (int right = 0; right < static_cast<int>(s.size()); ++right) {
            ++counts[s[right]];
            while (static_cast<int>(counts.size()) > k) {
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
    public int lengthOfLongestSubstringKDistinct(String s, int k) {
        if (k == 0) return 0;
        Map<Character, Integer> counts = new HashMap<>();
        int left = 0, best = 0;
        for (int right = 0; right < s.length(); right++) {
            char ch = s.charAt(right);
            counts.put(ch, counts.getOrDefault(ch, 0) + 1);
            while (counts.size() > k) {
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

- **Time Complexity:** $O(N)$ — Each character is added and removed at most once.
- **Space Complexity:** $O(K)$ — The map holds at most $K + 1$ distinct keys.

---

### Takeaway Pattern & Interview Traps

1. **Streaming Follow-up:** If `s` is a stream that doesn't fit in memory, store `{char: last_seen_index}` in an ordered map / `OrderedDict` so you can jump `left` directly in $O(1)$ without indexing `s[left]`.
