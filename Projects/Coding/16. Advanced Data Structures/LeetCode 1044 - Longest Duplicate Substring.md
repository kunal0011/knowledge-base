---
date: "2026-12-03"
type: leetcode-solution
category: "Advanced Data Structures"
folder: "16. Advanced Data Structures"
title: "LeetCode 1044: Longest Duplicate Substring"
tags:
  - leetcode
  - coding
  - suffix-array
  - lcp
  - rolling-hash
  - amazon
  - google
---

# LeetCode 1044: Longest Duplicate Substring

**Target Companies:** Amazon, Google, Meta  
**Difficulty:** Hard  
**Topic:** Suffix Array + Kasai's LCP / Binary Search + Rabin-Karp Rolling Hash

---

### Problem Statement

Given a string `s`, consider all *duplicated substrings*: (contiguous) substrings of `s` that occur 2 or more times (occurrences may overlap). Return **any** duplicated substring that has the longest possible length (or `""` if none exists).

---

### Constraints
- $2 \le \text{s.length} \le 3 \times 10^4$
- `s` consists of lowercase English letters.

---

### Key Idea & Intuition

1. **Suffix Array + Kasai's LCP:**
   - Any duplicated substring of length $L$ is a common prefix of at least two suffixes.
   - In the sorted Suffix Array `SA`, the two suffixes with the longest common prefix must be **adjacent**!
   - Thus, the answer is simply the substring of length `max(LCP)` starting at `SA[idx]` where `LCP[idx]` is maximized.
2. **Alternative (Binary Search on Length + Rabin-Karp Rolling Hash):**
   - Monotonicity: if a duplicate of length $L$ exists, a duplicate of length $L - 1$ also exists. Binary search $L \in [1, N-1]$ and check with a 64-bit / double rolling hash in $O(N \log N)$.

---

### Implementations

#### Python 3 (Binary Search + Double-Mod Rolling Hash — $O(N \log N)$)
```python
class Solution:
    def longestDupSubstring(self, s: str) -> str:
        n = len(s)
        nums = [ord(c) - ord("a") for c in s]
        base1, mod1 = 26, 10**9 + 7
        base2, mod2 = 27, 10**9 + 9

        def check(length: int) -> int:
            h1 = h2 = 0
            for i in range(length):
                h1 = (h1 * base1 + nums[i]) % mod1
                h2 = (h2 * base2 + nums[i]) % mod2
            seen = {(h1, h2)}
            p1 = pow(base1, length, mod1)
            p2 = pow(base2, length, mod2)
            for start in range(1, n - length + 1):
                h1 = (h1 * base1 - nums[start - 1] * p1 + nums[start + length - 1]) % mod1
                h2 = (h2 * base2 - nums[start - 1] * p2 + nums[start + length - 1]) % mod2
                if (h1, h2) in seen:
                    return start
                seen.add((h1, h2))
            return -1

        l, r = 1, n - 1
        best_start, best_len = 0, 0
        while l <= r:
            mid = (l + r) // 2
            pos = check(mid)
            if pos != -1:
                best_start, best_len = pos, mid
                l = mid + 1
            else:
                r = mid - 1
        return s[best_start : best_start + best_len]
```

*(Note: Using the Suffix Array + Kasai's LCP template from [04. Suffix Array, LCP & Suffix Tree](./04.%20Suffix%20Array%2C%20LCP%20%26%20Suffix%20Tree.md) gives a deterministic, collision-free solution in $O(N \log N)$ time and $O(N)$ space.)*

---

### Complexity
- **Time:** $O(N \log N)$.
- **Space:** $O(N)$.
