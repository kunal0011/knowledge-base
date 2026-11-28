---
date: "2026-11-27"
type: leetcode-solution
category: "Linked List"
folder: "07. Linked List"
title: "LeetCode 460: LFU Cache"
tags:
  - leetcode
  - coding
  - linked-list
  - hash-table
  - design
  - google
  - amazon
---

# LeetCode 460: LFU Cache

**Target Companies:** Google, Amazon, DoorDash, Microsoft  
**Difficulty:** Hard  
**Topic:** Hash Map + Frequency-Bucket Doubly Linked Lists ($O(1)$ Operations)

---

### Problem Statement

Design and implement a data structure for a **Least Frequently Used (LFU)** cache.

Implement the `LFUCache` class:
- `LFUCache(int capacity)` Initializes the object with the `capacity` of the data structure.
- `int get(int key)` Gets the value of the `key` if the key exists in the cache. Otherwise, returns `-1`.
- `void put(int key, int value)` Update the value of the `key` if present, or inserts the `key` if not already present. When the cache reaches its `capacity`, invalidate and remove the **least frequently used** key before inserting a new item. For ties, invalidate the **least recently used** key.

Both `get` and `put` must run in **$O(1)$ average time complexity**.

---

### Input & Output Formats & Constraints

- **Input:** `capacity: int`, `key: int`, `value: int`
- **Output:** `int` for `get`
- **Constraints:**
  - $1 \le \text{capacity} \le 10^4$
  - $0 \le \text{key} \le 10^5$, $0 \le \text{value} \le 10^9$
  - At most $2 \times 10^5$ calls to `get` and `put`.

---

### Key Idea & Intuition

Maintain:
1. `key_to_node`: maps `key -> Node(key, val, freq)`.
2. `freq_to_list`: maps `freq -> DoublyLinkedList` (ordered by recency, MRU at front, LRU at back).
3. `min_freq`: tracks the current minimum frequency across all cached keys.

On `touch(node)`:
- Remove `node` from `freq_to_list[node.freq]`.
- If `node.freq == min_freq` and `freq_to_list[node.freq]` is now empty, increment `min_freq += 1`.
- Increment `node.freq += 1` and insert `node` at the front of `freq_to_list[node.freq]`.

---

### Solution Approach (Step-by-Step)

1. **`get(key)`:** If missing return `-1`; else `touch(node)` and return `node.val`.
2. **`put(key, value)`:**
   - If `capacity == 0`: return.
   - If `key` exists: update `node.val = value`, `touch(node)`.
   - Else:
     - If `len(key_to_node) == capacity`: pop LRU node from `freq_to_list[min_freq]` and delete from `key_to_node`.
     - Create `Node(key, value, freq=1)`, add to `freq_to_list[1]`, `key_to_node[key] = node`, set `min_freq = 1`.

---

### Visual Algorithm Walkthrough

```
capacity = 2
put(1, 1) -> freq 1: [1], min_freq = 1
put(2, 2) -> freq 1: [2, 1], min_freq = 1
get(1)    -> touch(1): freq 1: [2], freq 2: [1], min_freq = 1
put(3, 3) -> evict LRU of freq 1 (key 2), insert 3 at freq 1:
             freq 1: [3], freq 2: [1], min_freq = 1
```

---

### Solved Examples with Multiple Inputs

#### Example 1
- **Calls:** `LFUCache(2), put(1,1), put(2,2), get(1), put(3,3), get(2), get(3)`
- **Outputs:** `1, -1, 3`

---

### Multi-Language Implementations

#### 1. Python 3 (Clean, Typed)
```python
from collections import defaultdict, OrderedDict

class LFUCache:
    def __init__(self, capacity: int) -> None:
        self.cap = capacity
        self.min_freq = 0
        self.key_to_val_freq: dict[int, list[int]] = {}
        self.freq_to_keys: dict[int, OrderedDict[int, None]] = defaultdict(OrderedDict)

    def _touch(self, key: int) -> None:
        val, freq = self.key_to_val_freq[key]
        del self.freq_to_keys[freq][key]
        if not self.freq_to_keys[freq]:
            del self.freq_to_keys[freq]
            if freq == self.min_freq:
                self.min_freq += 1
        new_freq = freq + 1
        self.key_to_val_freq[key][1] = new_freq
        self.freq_to_keys[new_freq][key] = None

    def get(self, key: int) -> int:
        if key not in self.key_to_val_freq:
            return -1
        self._touch(key)
        return self.key_to_val_freq[key][0]

    def put(self, key: int, value: int) -> None:
        if self.cap == 0:
            return
        if key in self.key_to_val_freq:
            self.key_to_val_freq[key][0] = value
            self._touch(key)
            return
        if len(self.key_to_val_freq) == self.cap:
            evict_key, _ = self.freq_to_keys[self.min_freq].popitem(last=False)
            if not self.freq_to_keys[self.min_freq]:
                del self.freq_to_keys[self.min_freq]
            del self.key_to_val_freq[evict_key]
        self.key_to_val_freq[key] = [value, 1]
        self.freq_to_keys[1][key] = None
        self.min_freq = 1
```

#### 2. C++ (C++17 / STL)
```cpp
#include <list>
#include <unordered_map>

class LFUCache {
    struct Entry {
        int val;
        int freq;
        std::list<int>::iterator it;
    };
    int cap_, min_freq_ = 0;
    std::unordered_map<int, Entry> cache_;
    std::unordered_map<int, std::list<int>> buckets_;

    void touch(int key) {
        auto& e = cache_[key];
        buckets_[e.freq].erase(e.it);
        if (buckets_[e.freq].empty()) {
            buckets_.erase(e.freq);
            if (e.freq == min_freq_) ++min_freq_;
        }
        ++e.freq;
        buckets_[e.freq].push_front(key);
        e.it = buckets_[e.freq].begin();
    }

public:
    LFUCache(int capacity) : cap_(capacity) {}

    int get(int key) {
        if (cache_.find(key) == cache_.end()) return -1;
        touch(key);
        return cache_[key].val;
    }

    void put(int key, int value) {
        if (cap_ == 0) return;
        if (cache_.find(key) != cache_.end()) {
            cache_[key].val = value;
            touch(key);
            return;
        }
        if (static_cast<int>(cache_.size()) == cap_) {
            int evict = buckets_[min_freq_].back();
            buckets_[min_freq_].pop_back();
            if (buckets_[min_freq_].empty()) buckets_.erase(min_freq_);
            cache_.erase(evict);
        }
        min_freq_ = 1;
        buckets_[1].push_front(key);
        cache_[key] = {value, 1, buckets_[1].begin()};
    }
};
```

#### 3. Java (Modern, Typed)
```java
import java.util.HashMap;
import java.util.LinkedHashSet;
import java.util.Map;

class LFUCache {
    private final int cap;
    private int minFreq = 0;
    private final Map<Integer, Integer> vals = new HashMap<>();
    private final Map<Integer, Integer> freqs = new HashMap<>();
    private final Map<Integer, LinkedHashSet<Integer>> buckets = new HashMap<>();

    public LFUCache(int capacity) {
        this.cap = capacity;
    }

    private void touch(int key) {
        int f = freqs.get(key);
        freqs.put(key, f + 1);
        buckets.get(f).remove(key);
        if (buckets.get(f).isEmpty()) {
            buckets.remove(f);
            if (f == minFreq) minFreq++;
        }
        buckets.computeIfAbsent(f + 1, k -> new LinkedHashSet<>()).add(key);
    }

    public int get(int key) {
        if (!vals.containsKey(key)) return -1;
        touch(key);
        return vals.get(key);
    }

    public void put(int key, int value) {
        if (cap == 0) return;
        if (vals.containsKey(key)) {
            vals.put(key, value);
            touch(key);
            return;
        }
        if (vals.size() == cap) {
            LinkedHashSet<Integer> minBucket = buckets.get(minFreq);
            int evict = minBucket.iterator().next();
            minBucket.remove(evict);
            if (minBucket.isEmpty()) buckets.remove(minFreq);
            vals.remove(evict);
            freqs.remove(evict);
        }
        vals.put(key, value);
        freqs.put(key, 1);
        buckets.computeIfAbsent(1, k -> new LinkedHashSet<>()).add(key);
        minFreq = 1;
    }
}
```

---

### Complexity Analysis

- **Time Complexity:** $O(1)$ average for both `get` and `put`.
- **Space Complexity:** $O(\text{capacity})$.

---

### Takeaway Pattern & Interview Traps

1. **Always Reset `min_freq = 1` on New Insert:** A newly inserted key always has frequency `1`, so `min_freq` becomes `1` regardless of how high `min_freq` was before.
