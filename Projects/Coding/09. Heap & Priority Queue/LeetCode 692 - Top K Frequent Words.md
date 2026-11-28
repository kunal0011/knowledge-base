---
date: "2026-11-27"
type: leetcode-solution
category: "Heap & Priority Queue"
folder: "09. Heap & Priority Queue"
title: "LeetCode 692: Top K Frequent Words"
tags:
  - leetcode
  - coding
  - heap
  - hash-table
  - sorting
  - amazon
  - google
---

# LeetCode 692: Top K Frequent Words

**Target Companies:** Amazon (#1 Heap + Tie-Break), Google, Meta, Bloomberg  
**Difficulty:** Medium  
**Topic:** Frequency Map + Custom-Comparator Min-Heap

---

### Problem Statement

Given an array of strings `words` and an integer `k`, return *the `k` most frequent strings*.

Return the answer **sorted** by the frequency from highest to lowest. Sort the words with the same frequency by their **lexicographical order**.

---

### Input & Output Formats & Constraints

- **Input:** `words: List[str]`, `k: int`
- **Output:** `List[str]`
- **Constraints:**
  - $1 \le \text{words.length} \le 500$
  - $1 \le \text{words}[i].\text{length} \le 10$
  - $1 \le k \le \text{number of unique words}$

---

### Key Idea & Intuition

Count frequencies in a hash map. To achieve $O(N \log K)$ instead of $O(N \log N)$:
Maintain a **size-$k$ Min-Heap** where "smaller" means:
1. Lower frequency, OR
2. Equal frequency and **lexicographically larger** word (so worse tie-break words get evicted first!).

---

### Solution Approach (Step-by-Step)

1. Count frequencies `freq = Counter(words)`.
2. Maintain a size-$k$ min-heap with custom comparator (or wrapper class in Python/Java/C++).
3. Pop all $k$ elements from the min-heap and reverse the result so highest frequency comes first.

---

### Visual Algorithm Walkthrough

```
words = ["i", "love", "leetcode", "i", "love", "coding"], k = 2
freq = {"i": 2, "love": 2, "leetcode": 1, "coding": 1}
Top 2 by (-freq, word): ["i", "love"]
```

---

### Solved Examples with Multiple Inputs

#### Example 1
- **Input:** `words = ["i","love","leetcode","i","love","coding"], k = 2`
- **Output:** `["i","love"]`

#### Example 2
- **Input:** `words = ["the","day","is","sunny","the","the","the","sunny","is","is"], k = 4`
- **Output:** `["the","is","sunny","day"]`

---

### Multi-Language Implementations

#### 1. Python 3 (Clean, Typed)
```python
from collections import Counter
import heapq
from typing import List

class _WordFreq:
    def __init__(self, word: str, freq: int) -> None:
        self.word = word
        self.freq = freq

    def __lt__(self, other: "_WordFreq") -> bool:
        if self.freq != other.freq:
            return self.freq < other.freq
        return self.word > other.word  # Reverse lex for min-heap eviction

class Solution:
    def topKFrequent(self, words: List[str], k: int) -> List[str]:
        counts = Counter(words)
        min_heap: List[_WordFreq] = []
        for word, freq in counts.items():
            heapq.heappush(min_heap, _WordFreq(word, freq))
            if len(min_heap) > k:
                heapq.heappop(min_heap)
        res = [heapq.heappop(min_heap).word for _ in range(k)]
        return res[::-1]
```

#### 2. C++ (C++17 / STL)
```cpp
#include <algorithm>
#include <queue>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

class Solution {
public:
    std::vector<std::string> topKFrequent(const std::vector<std::string>& words, int k) {
        std::unordered_map<std::string, int> counts;
        for (const auto& w : words) ++counts[w];

        using Entry = std::pair<int, std::string>;
        auto cmp = [](const Entry& a, const Entry& b) {
            if (a.first != b.first) return a.first > b.first; // min-heap by freq
            return a.second < b.second;                         // max-heap by lex
        };
        std::priority_queue<Entry, std::vector<Entry>, decltype(cmp)> pq(cmp);

        for (const auto& [w, f] : counts) {
            pq.emplace(f, w);
            if (static_cast<int>(pq.size()) > k) pq.pop();
        }

        std::vector<std::string> res(k);
        for (int i = k - 1; i >= 0; --i) {
            res[i] = pq.top().second;
            pq.pop();
        }
        return res;
    }
};
```

#### 3. Java (Modern, Typed)
```java
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.PriorityQueue;

class Solution {
    public List<String> topKFrequent(String[] words, int k) {
        Map<String, Integer> counts = new HashMap<>();
        for (String w : words) counts.put(w, counts.getOrDefault(w, 0) + 1);

        PriorityQueue<String> pq = new PriorityQueue<>((a, b) -> {
            int diff = counts.get(a) - counts.get(b);
            return diff != 0 ? diff : b.compareTo(a);
        });

        for (String w : counts.keySet()) {
            pq.offer(w);
            if (pq.size() > k) pq.poll();
        }

        List<String> res = new ArrayList<>(k);
        while (!pq.isEmpty()) res.add(pq.poll());
        Collections.reverse(res);
        return res;
    }
}
```

---

### Complexity Analysis

- **Time Complexity:** $O(N \log K)$ — Each unique word is pushed/popped in a heap of size at most $K$.
- **Space Complexity:** $O(N)$ — Frequency map.

---

### Takeaway Pattern & Interview Traps

1. **Inverted Tie-Breaker in Min-Heap:** In a min-heap, the *worst* element sits at the top to be evicted. On frequency ties, `"b"` is worse than `"a"`, so `"b"` must compare *smaller* than `"a"` in the min-heap!
