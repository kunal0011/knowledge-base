---
date: "2026-11-27"
type: leetcode-solution
category: "Arrays & Hashing"
folder: "01. Arrays & Hashing"
title: "LeetCode 271: Encode and Decode Strings"
tags:
  - leetcode
  - coding
  - arrays-and-hashing
  - string-design
  - meta
  - google
---

# LeetCode 271: Encode and Decode Strings

**Target Companies:** Meta (Top Classic), Google, Amazon, Uber  
**Difficulty:** Medium  
**Topic:** Length-Prefixed Framing / String Serialization

---

### Problem Statement

Design an algorithm to encode a list of strings to a single string. The encoded string is then sent over the network and is decoded back to the original list of strings.

Implement the `encode` and `decode` methods. You are **not** allowed to solve the problem using any serialize methods (such as `eval` or `json`).

---

### Input & Output Formats & Constraints

- **Input:** `strs: List[str]`
- **Output:** `encode(strs) -> str`, `decode(s) -> List[str]`
- **Constraints:**
  - $0 \le \text{strs.length} \le 200$
  - $0 \le \text{strs}[i].\text{length} \le 200$
  - `strs[i]` contains any possible characters out of 256 valid ASCII characters (including `#`, `/`, spaces, and empty strings).

---

### Key Idea & Intuition

- **Why Delimiter-Only Fails:**
  - Using a simple delimiter like `,` or `#` fails if the input strings themselves contain `,` or `#`.
- **Length-Prefixed Framing (Chunked Transfer Encoding):**
  - Prefix each string with `<length>#<string>`.
  - Even if `<string>` contains `#` or digits, `decode` reads the integer length up to the first `#`, then slices/reads **exactly** `length` characters without interpreting their contents!

---

### Solution Approach (Step-by-Step)

1. **Encode:** For each `s` in `strs`, append `f"{len(s)}#{s}"` to a buffer and join.
2. **Decode:** Maintain pointer `i = 0`:
   - Find the next `#` at index `j` starting from `i`.
   - Parse `length = int(s[i:j])`.
   - Extract `word = s[j + 1 : j + 1 + length]`.
   - Advance `i = j + 1 + length`.

---

### Visual Algorithm Walkthrough

```
strs = ["lint", "code#1", "", "you"]

Encode:
  "lint"   -> "4#lint"
  "code#1" -> "6#code#1"
  ""       -> "0#"
  "you"    -> "3#you"
Encoded: "4#lint6#code#10#3#you"

Decode:
  i=0: j=1 ('#'), len=4 -> "lint",   i=6
  i=6: j=7 ('#'), len=6 -> "code#1", i=14
  i=14: j=15 ('#'), len=0 -> "",     i=16
  i=16: j=17 ('#'), len=3 -> "you",  i=21 (done)
```

---

### Solved Examples with Multiple Inputs

#### Example 1: Strings Containing Delimiter
- **Input:** `["hello#world", "a#b#c"]`
- **Encoded:** `"11#hello#world5#a#b#c"`
- **Output:** `["hello#world", "a#b#c"]`

#### Example 2: Empty Strings
- **Input:** `["", ""]`
- **Encoded:** `"0#0#"`
- **Output:** `["", ""]`

---

### Multi-Language Implementations

#### 1. Python 3 (Clean, Typed)
```python
from typing import List

class Codec:
    def encode(self, strs: List[str]) -> str:
        return "".join(f"{len(s)}#{s}" for s in strs)

    def decode(self, s: str) -> List[str]:
        res: List[str] = []
        i = 0
        n = len(s)
        while i < n:
            j = s.find("#", i)
            length = int(s[i:j])
            start = j + 1
            res.append(s[start : start + length])
            i = start + length
        return res
```

#### 2. C++ (C++17 / STL)
```cpp
#include <string>
#include <vector>

class Codec {
public:
    std::string encode(const std::vector<std::string>& strs) {
        std::string out;
        for (const auto& s : strs) {
            out += std::to_string(s.size()) + '#' + s;
        }
        return out;
    }

    std::vector<std::string> decode(const std::string& s) {
        std::vector<std::string> res;
        size_t i = 0;
        while (i < s.size()) {
            size_t j = s.find('#', i);
            size_t len = std::stoul(s.substr(i, j - i));
            res.push_back(s.substr(j + 1, len));
            i = j + 1 + len;
        }
        return res;
    }
};
```

#### 3. Java (Modern, Typed)
```java
import java.util.ArrayList;
import java.util.List;

public class Codec {
    public String encode(List<String> strs) {
        StringBuilder sb = new StringBuilder();
        for (String s : strs) {
            sb.append(s.length()).append('#').append(s);
        }
        return sb.toString();
    }

    public List<String> decode(String s) {
        List<String> res = new ArrayList<>();
        int i = 0;
        while (i < s.length()) {
            int j = s.indexOf('#', i);
            int len = Integer.parseInt(s.substring(i, j));
            int start = j + 1;
            res.add(s.substring(start, start + len));
            i = start + len;
        }
        return res;
    }
}
```

---

### Complexity Analysis

- **Time Complexity:** $O(N)$ for both `encode` and `decode`, where $N$ is the total number of characters across all strings.
- **Space Complexity:** $O(N)$ for the encoded string / output list ($O(1)$ auxiliary space beyond the output).

---

### Takeaway Pattern & Interview Traps

1. **Network Protocol Framing:** Length-prefixing is the exact principle behind HTTP chunked encoding and Protobuf length-delimited fields.
2. **Escaping vs. Length-Prefixing:** Escaping (`\#`, `\\`) works too, but length-prefixing is cleaner, faster, and avoids double-scanning escape characters.
