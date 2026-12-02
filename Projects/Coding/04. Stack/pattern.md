# Chapter 04: Stack — Pattern Guide

> **Navigation:** [← Sliding Window](../03.%20Sliding%20Window/pattern.md) | [Coding Home](../README.md) | [Masterclass Index](../Coding%20-%20LeetCode%20Masterclass%20Index.md) | [Next: Queue →](../05.%20Queue/pattern.md)

---

## 1. Core Intuition & When to Reach for This Chapter

A Stack is a **LIFO (Last-In, First-Out)** memory of *unresolved* state—most recently opened brackets, pending arithmetic operators, or elements waiting for a **next greater/smaller** neighbor.

**Reach for a Stack when you see:**
- **Nested structure** (parentheses, HTML/path segments, `3[a2[c]]` decoding).
- **Expression evaluation** (RPN, `+ - * /` precedence, unary signs).
- **Next Greater / Next Smaller Element** or **largest rectangle / trapped water** (Monotonic Stack).
- **Adjacent cancellation** (asteroid collisions, duplicate removal).

---

## 2. Pattern Ideation & Decision Flowchart

```mermaid
flowchart TD
    A["Stack Problem"] --> B{"Looking for Next Greater/Smaller<br/>or Histogram Area?"}
    B -- "Yes" --> P1["Pattern 1: Monotonic Stack"]
    B -- "No" --> C{"Nested brackets, paths,<br/>or collisions?"}
    C -- "Brackets / Collisions / Paths" --> P2["Pattern 2: Matching & Cancellation Stack"]
    C -- "Math expressions (+, -, *, /)" --> P3["Pattern 3: Expression Evaluation & Precedence"]
    C -- "Min/Max in O(1) or Queue/Tree" --> P4["Pattern 4: Stack Design & Structural Traversal"]
```

---

## 3. Sub-Patterns, Templates & Chapter Problems

### Pattern 1: Monotonic Stack (Next Greater / Smaller & Greedy Lexicographical)
- **Core Idea:** Maintain a stack of indices whose values are strictly increasing or decreasing. When a new element `nums[i]` breaks monotonicity, pop elements—at that exact moment, `nums[i]` is the **Next Greater (or Smaller)** element for every popped item, and the new stack top is its **Previous Greater (or Smaller)** element!
- **Trigger Signals:** *"Next warmer day"*, *"largest rectangle in histogram"*, *"trapping rain water"*, *"remove K digits / smallest lexicographical subsequence"*.
- **Template (Next Greater Element):**
  ```python
  stack = []  # stores indices, values decreasing
  ans = [-1] * len(nums)
  for i, x in enumerate(nums):
      while stack and nums[stack[-1]] < x:
          ans[stack.pop()] = x
      stack.append(i)
  ```
- **Problems:**
  - [LeetCode 739 - Daily Temperatures](./LeetCode%20739%20-%20Daily%20Temperatures.md) *(Medium)* — Classic monotonic decreasing stack for next warmer day.
  - [LeetCode 901 - Online Stock Span](./LeetCode%20901%20-%20Online%20Stock%20Span.md) *(Medium)* — Compress `(price, span)` pairs on a decreasing stack.
  - [LeetCode 42 - Trapping Rain Water](./LeetCode%2042%20-%20Trapping%20Rain%20Water.md) *(Hard)* — Layer-by-layer horizontal water trapping on pop.
  - [LeetCode 84 - Largest Rectangle in Histogram](./LeetCode%2084%20-%20Largest%20Rectangle%20in%20Histogram.md) *(Hard)* — Monotonic increasing stack finds left & right smaller boundaries.
  - [LeetCode 85 - Maximal Rectangle](./LeetCode%2085%20-%20Maximal%20Rectangle.md) *(Hard)* — Reduce each row to LC 84 Histogram.
  - [LeetCode 402 - Remove K Digits](./LeetCode%20402%20-%20Remove%20K%20Digits.md) *(Medium)* — Pop larger digits while `k > 0` for smallest number.
  - [LeetCode 316 - Remove Duplicate Letters](./LeetCode%20316%20-%20Remove%20Duplicate%20Letters.md) *(Medium)* — Monotonic increasing stack + `last_occurrence` & `visited` set.
  - [LeetCode 321 - Create Maximum Number](./LeetCode%20321%20-%20Create%20Maximum%20Number.md) *(Hard)* — Extract max length-$i$ subsequence via monotonic stack + merge.
  - [LeetCode 456 - 132 Pattern](./LeetCode%20456%20-%20132%20Pattern.md) *(Medium)* — Scan right-to-left keeping `third` (max popped `2`) and stack (`3`).
  - [LeetCode 581 - Shortest Unsorted Continuous Subarray](./LeetCode%20581%20-%20Shortest%20Unsorted%20Continuous%20Subarray.md) *(Medium)* — Monotonic stack (or $O(1)$ space extremes sweep) for left/right bounds.
  - [LeetCode 654 - Maximum Binary Tree](./LeetCode%20654%20-%20Maximum%20Binary%20Tree.md) *(Medium)* — Cartesian tree construction in $O(N)$ via decreasing stack.

### Pattern 2: Parenthesis Matching, Decoding & Cancellation
- **Core Idea:** Push opening tokens or active states onto the stack; pop/cancel when a matching closer or opposite-direction item arrives.
- **Problems:**
  - [LeetCode 20 - Valid Parentheses](./LeetCode%2020%20-%20Valid%20Parentheses.md) *(Easy)* — Bracket type matching.
  - [LeetCode 32 - Longest Valid Parentheses](./LeetCode%2032%20-%20Longest%20Valid%20Parentheses.md) *(Hard)* — Store indices with `-1` base sentinel (or 2-pass counter).
  - [LeetCode 1249 - Minimum Remove to Make Valid Parentheses](./LeetCode%201249%20-%20Minimum%20Remove%20to%20Make%20Valid%20Parentheses.md) *(Medium)* — Track unmatched `(` indices and mark invalid `)`.
  - [LeetCode 71 - Simplify Path](./LeetCode%2071%20-%20Simplify%20Path.md) *(Medium)* — Split by `/`, pop on `..`, ignore `.`.
  - [LeetCode 394 - Decode String](./LeetCode%20394%20-%20Decode%20String.md) *(Medium)* — Push `(prev_str, k)` onto stack on `[`.
  - [LeetCode 735 - Asteroid Collision](./LeetCode%20735%20-%20Asteroid%20Collision.md) *(Medium)* — Right-moving asteroids on stack collide with incoming left-moving ones.

### Pattern 3: Expression Evaluation & Operator Precedence
- **Core Idea:** Use a stack to defer lower-precedence operations (`+`, `-`) while immediately evaluating higher-precedence ones (`*`, `/`), or push `(running_res, sign)` when entering `(`.
- **Problems:**
  - [LeetCode 150 - Evaluate Reverse Polish Notation](./LeetCode%20150%20-%20Evaluate%20Reverse%20Polish%20Notation.md) *(Medium)* — Push operands, pop two on operator.
  - [LeetCode 224 - Basic Calculator](./LeetCode%20224%20-%20Basic%20Calculator.md) *(Hard)* — Stack saves `(res, sign)` at `(`.
  - [LeetCode 227 - Basic Calculator II](./LeetCode%20227%20-%20Basic%20Calculator%20II.md) *(Medium)* — Push `+num/-num`, pop-and-eval `*` / `/` immediately.

### Pattern 4: Stack Design & Iterative Structural Traversal
- **Core Idea:** Augment stack entries with state (e.g., `(val, current_min)`), simulate a stack with queues, or replace recursion with an explicit stack for trees/lists.
- **Problems:**
  - [LeetCode 155 - Min Stack (Single Stack Technique)](./LeetCode%20155%20-%20Min%20Stack%20%28Single%20Stack%20Technique%29.md) *(Medium)* — Prefix minimum invariant per node.
  - [LeetCode 225 - Implement Stack using Queues](./LeetCode%20225%20-%20Implement%20Stack%20using%20Queues.md) *(Easy)* — Rotate queue on push so newest is at front.
  - [LeetCode 114 - Flatten Binary Tree to Linked List](./LeetCode%20114%20-%20Flatten%20Binary%20Tree%20to%20Linked%20List.md) *(Medium)* — Explicit preorder stack (or Morris $O(1)$ space).
  - [LeetCode 143 - Reorder List](./LeetCode%20143%20-%20Reorder%20List.md) *(Medium)* — Stack reversal (or midpoint split + in-place reverse).

---

## 4. Cross-Chapter Bridges & Tradeoffs
- **Monotonic Stack vs. Dynamic Programming:** In *Trapping Rain Water* (LC 42) and *Longest Valid Parentheses* (LC 32), a stack processes boundaries online in one pass, while [12. Dynamic Programming](../12.%20Dynamic%20Programming/pattern.md) uses prefix/suffix arrays or DP states.
- **Stack vs. Recursion:** Every DFS/expression parser in [08. Trees](../08.%20Trees/pattern.md) and [10. Backtracking](../10.%20Backtracking/pattern.md) can be converted to an explicit stack to prevent call-stack overflow.
