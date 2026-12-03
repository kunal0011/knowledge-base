---
date: "2026-12-03"
type: leetcode-solution
category: "Advanced Data Structures"
folder: "16. Advanced Data Structures"
title: "LeetCode 352: Data Stream as Disjoint Intervals"
tags:
  - leetcode
  - coding
  - red-black-tree
  - treemap
  - intervals
  - google
---

# LeetCode 352: Data Stream as Disjoint Intervals

**Target Companies:** Google, Meta, Amazon, LinkedIn  
**Difficulty:** Hard  
**Topic:** Self-Balancing BST (`TreeMap` / `std::map`) / Dynamic Interval Merging

---

### Problem Statement

Given a data stream input of non-negative integers `a_1, a_2, ..., a_n`, summarize the numbers seen so far as a list of disjoint intervals:
- `addNum(int value)`: Adds `value` to the stream.
- `getIntervals()`: Returns a sorted list of disjoint intervals `[start_i, end_i]`.

---

### Key Idea & Intuition

When a new `val` arrives, there are 5 cases relative to its **immediate predecessor** (`floor` interval `[l1, r1]` with `l1 <= val`) and **immediate successor** (`ceiling` interval `[l2, r2]` with `l2 > val`):
1. Already inside `[l1, r1]` (`val <= r1`) → do nothing.
2. Bridges both (`r1 + 1 == val` and `val + 1 == l2`) → merge into `[l1, r2]` and delete `l2`.
3. Extends left (`r1 + 1 == val`) → update `r1 = val`.
4. Extends right (`val + 1 == l2`) → replace `[l2, r2]` with `[val, r2]`.
5. Otherwise → insert `[val, val]`.

Using a Red-Black Tree (`TreeMap` in Java, `std::map` in C++, or `bisect` / `SortedDict` in Python) finds `floor` and `ceiling` in $O(\log N)$!

---

### Implementations

#### Java (`TreeMap` — Red-Black Tree)
```java
class SummaryRanges {
    private final TreeMap<Integer, Integer> map = new TreeMap<>();

    public void addNum(int val) {
        if (map.containsKey(val)) return;
        Integer l = map.lowerKey(val);
        Integer r = map.higherKey(val);

        if (l != null && map.get(l) >= val) return; // Already covered

        boolean mergeLeft = (l != null && map.get(l) + 1 == val);
        boolean mergeRight = (r != null && val + 1 == r);

        if (mergeLeft && mergeRight) {
            map.put(l, map.get(r));
            map.remove(r);
        } else if (mergeLeft) {
            map.put(l, val);
        } else if (mergeRight) {
            map.put(val, map.get(r));
            map.remove(r);
        } else {
            map.put(val, val);
        }
    }

    public int[][] getIntervals() {
        int[][] res = new int[map.size()][2];
        int i = 0;
        for (var e : map.entrySet()) {
            res[i][0] = e.getKey();
            res[i][1] = e.getValue();
            i++;
        }
        return res;
    }
}
```

#### Python 3 (Ordered List + Binary Search)
```python
import bisect

class SummaryRanges:
    def __init__(self):
        self.intervals = []  # sorted disjoint [start, end]

    def addNum(self, val: int) -> None:
        i = bisect.bisect_left(self.intervals, [val, val])
        if i < len(self.intervals) and self.intervals[i][0] == val:
            return  # Already the exact start of intervals[i]
        if i > 0 and self.intervals[i - 1][1] >= val:
            return  # Already covered by intervals[i - 1]
        merge_left = i > 0 and self.intervals[i - 1][1] + 1 == val
        merge_right = i < len(self.intervals) and val + 1 == self.intervals[i][0]

        if merge_left and merge_right:
            self.intervals[i - 1][1] = self.intervals[i][1]
            self.intervals.pop(i)
        elif merge_left:
            self.intervals[i - 1][1] = val
        elif merge_right:
            self.intervals[i][0] = val
        else:
            self.intervals.insert(i, [val, val])

    def getIntervals(self) -> list[list[int]]:
        return self.intervals
```

#### C++ (`std::map` — Red-Black Tree)
```cpp
class SummaryRanges {
    map<int, int> intervals; // start -> end
public:
    void addNum(int value) {
        auto it = intervals.upper_bound(value);
        if (it != intervals.begin()) {
            auto prevIt = prev(it);
            if (prevIt->second >= value) return; // Already covered
            if (prevIt->second + 1 == value) {
                if (it != intervals.end() && value + 1 == it->first) {
                    prevIt->second = it->second;
                    intervals.erase(it);
                } else {
                    prevIt->second = value;
                }
                return;
            }
        }
        if (it != intervals.end() && value + 1 == it->first) {
            int end = it->second;
            intervals.erase(it);
            intervals[value] = end;
        } else {
            intervals[value] = value;
        }
    }

    vector<vector<int>> getIntervals() {
        vector<vector<int>> res;
        res.reserve(intervals.size());
        for (const auto& [l, r] : intervals) res.push_back({l, r});
        return res;
    }
};
```

---

### Complexity
- **Java `TreeMap` / C++ `std::map`:** $O(\log N)$ per `addNum`, $O(N)$ per `getIntervals`.
- **Python `list` + `bisect`:** $O(N)$ worst-case `insert`/`pop`, $O(1)$ `getIntervals` (or $O(\log N)$ with `SortedDict`).
