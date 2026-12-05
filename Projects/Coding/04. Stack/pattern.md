# Chapter 04: Stack — Pattern Guide

> **Navigation:** [← Sliding Window](../03.%20Sliding%20Window/pattern.md) | [Coding Home](../README.md) | [Masterclass Index](../Coding%20-%20LeetCode%20Masterclass%20Index.md) | [Next: Queue →](../05.%20Queue/pattern.md)

---

## 1. Core Intuition & Complexity Cheat Sheet

A Stack is a **LIFO (Last-In, First-Out)** memory of *unresolved* state—most recently opened brackets, pending arithmetic operators, or elements waiting for a **next greater/smaller** neighbor. Each element is pushed and popped at most once, giving $O(N)$ amortized time.

**Reach for a Stack when you see:**
- **Nested structure** (parentheses, HTML/path segments, `3[a2[c]]` decoding).
- **Expression evaluation** (RPN, `+ - * /` precedence, unary signs).
- **Next Greater / Next Smaller Element** or **largest rectangle / trapped water** (Monotonic Stack).
- **Adjacent cancellation** (asteroid collisions, duplicate removal).

| Variety | Stack Stores | Pop Trigger | Complexity |
| :--- | :--- | :--- | :--- |
| Monotonic Stack (Next Greater/Smaller) | Indices (values monotonic) | Incoming `x` breaks monotonicity | $O(N)$ time, $O(N)$ space |
| Matching / Cancellation | Open tokens / indices / `(prev, k)` | Closing bracket or opposite collision | $O(N)$ time, $O(N)$ space |
| Expression Parser | Operands or `(res, sign)` | Operator or `)` | $O(N)$ time, $O(N)$ space |
| Min/Max Stack Design | `(val, curr_min)` pairs | Standard `pop()` | $O(1)$ per op |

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

## 3. Sub-Patterns, Short Notes, Techniques & Chapter Problems

### Pattern 1: Monotonic Stack (Next Greater / Smaller & Greedy Lexicographical)
- **Core Idea:** Maintain a stack of indices whose values are strictly increasing or decreasing. When a new element `nums[i]` breaks monotonicity, pop elements—at that exact moment, `nums[i]` is the **Next Greater (or Smaller)** element for every popped item, and the new stack top is its **Previous Greater (or Smaller)** element!
- **Short Notes & Techniques by Variety:**
  - **Next Greater / Stock Span:** Store `(price, span)` or indices on a **decreasing** stack. On pop, `span += stack.pop()[1]` compresses consecutive smaller days.
  - **Histogram / Maximal Rectangle (LC 84, 85):** Use an **increasing** stack with sentinel `0` appended at the end to flush remaining bars. On popping `h = heights[stack.pop()]`, the right boundary is `i`, the left boundary is `stack[-1]` (or `-1` if empty), so `width = i - left - 1`.
  - **Trapping Rain Water (LC 42):** Decreasing stack. When `height[i] > height[mid]`, `mid = stack.pop()`; if stack is non-empty, `left = stack[-1]`, trapped water layer = `(min(height[left], height[i]) - height[mid]) * (i - left - 1)`.
  - **Greedy Lexicographical Subsequence (LC 402, 316, 321):** Pop larger `stack[-1]` while `k > 0` (LC 402) or while `last_occ[stack[-1]] > i` and `ch not in seen` (LC 316). Strip leading zeros in LC 402!
  - **132 Pattern (LC 456):** Scan **right-to-left** with a decreasing stack (`3` candidates). Whenever `nums[i] > stack[-1]`, pop into `third` (`2` candidate, maximized). If we ever see `nums[i] < third`, we have `nums[i] < third < stack[-1]` (`1 < 2 < 3`)!
- **Common Pitfalls:** Forgetting the trailing sentinel `0` in Histogram (leaving bars un-popped); forgetting `k > 0` remaining at the end of *Remove K Digits* (`stack[:-k]`).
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

---

### Pattern 2: Parenthesis Matching, Decoding & Cancellation
- **Core Idea:** Push opening tokens or active states onto the stack; pop/cancel when a matching closer or opposite-direction item arrives.
- **Short Notes & Techniques by Variety:**
  - **Longest Valid Parentheses (LC 32):** Store **indices** with initial sentinel `stack = [-1]`. On `(`, push `i`. On `)`, `stack.pop()`; if `stack` becomes empty, push `i` as the new invalid boundary sentinel; else `ans = max(ans, i - stack[-1])`.
  - **Decode String `3[a2[c]]` (LC 394):** Maintain `(curr_str, curr_num)`. On `[`, push `(curr_str, curr_num)` and reset both. On `]`, pop `(prev_str, k)` and set `curr_str = prev_str + curr_str * k`.
  - **Asteroid Collision (LC 735):** Collision **only** occurs when `stack[-1] > 0` (moving right) and `ast < 0` (moving left). Use a `while` loop + `else:` block in Python so `ast` is appended only if it wasn't destroyed!
  - **Unix Path Simplification (LC 71):** `for part in path.split("/"):` ignore `""` and `"."`, pop if `part == ".."` (when non-empty), else push `part`. Return `"/" + "/".join(stack)`.
- **Common Pitfalls:** Checking `a * b < 0` in *Asteroid Collision* (a left-moving `-5` followed by right-moving `+5` never collide!); forgetting multi-digit numbers (`100[a]`) in *Decode String*.
- **Problems:**
  - [LeetCode 20 - Valid Parentheses](./LeetCode%2020%20-%20Valid%20Parentheses.md) *(Easy)* — Bracket type matching.
  - [LeetCode 32 - Longest Valid Parentheses](./LeetCode%2032%20-%20Longest%20Valid%20Parentheses.md) *(Hard)* — Store indices with `-1` base sentinel (or 2-pass counter).
  - [LeetCode 1249 - Minimum Remove to Make Valid Parentheses](./LeetCode%201249%20-%20Minimum%20Remove%20to%20Make%20Valid%20Parentheses.md) *(Medium)* — Track unmatched `(` indices and mark invalid `)`.
  - [LeetCode 71 - Simplify Path](./LeetCode%2071%20-%20Simplify%20Path.md) *(Medium)* — Split by `/`, pop on `..`, ignore `.`.
  - [LeetCode 394 - Decode String](./LeetCode%20394%20-%20Decode%20String.md) *(Medium)* — Push `(prev_str, k)` onto stack on `[`.
  - [LeetCode 735 - Asteroid Collision](./LeetCode%20735%20-%20Asteroid%20Collision.md) *(Medium)* — Right-moving asteroids on stack collide with incoming left-moving ones.

---

### Pattern 3: Expression Evaluation & Operator Precedence
- **Core Idea:** Use a stack to defer lower-precedence operations (`+`, `-`) while immediately evaluating higher-precedence ones (`*`, `/`), or push `(running_res, sign)` when entering `(`.
- **Short Notes & Techniques by Variety:**
  - **RPN (LC 150):** On binary operator `op`, pop `b = stack.pop()` then `a = stack.pop()` (order matters for `-` and `/`!). Use `int(a / b)` in Python for truncation toward zero (`-3 // 2 == -2` vs `int(-3 / 2) == -1`!).
  - **Basic Calculator II (`+ - * /`, no parens):** Track `prev_op = '+'` and `num = 0`. Trigger evaluation when `c in '+-*/'` OR at the last index `i == len(s) - 1`. Push `+num` or `-num`; for `*` / `/`, pop `top` and push `top * num` or `int(top / num)`. Sum stack at end!
  - **Basic Calculator (`+ - ( )`):** Track `res, num, sign = 0, 0, 1`. On `(`, push `res` then `sign`, reset `res = 0, sign = 1`. On `)`, add `sign * num`, multiply `res *= stack.pop()` (sign), then `res += stack.pop()` (outer result).
- **Common Pitfalls:** Python `//` floor-divides negative numbers instead of truncating toward zero (always use `int(a / b)`); forgetting to trigger the final operator at `i == len(s) - 1`.
- **Problems:**
  - [LeetCode 150 - Evaluate Reverse Polish Notation](./LeetCode%20150%20-%20Evaluate%20Reverse%20Polish%20Notation.md) *(Medium)* — Push operands, pop two on operator.
  - [LeetCode 224 - Basic Calculator](./LeetCode%20224%20-%20Basic%20Calculator.md) *(Hard)* — Stack saves `(res, sign)` at `(`.
  - [LeetCode 227 - Basic Calculator II](./LeetCode%20227%20-%20Basic%20Calculator%20II.md) *(Medium)* — Push `+num/-num`, pop-and-eval `*` / `/` immediately.

---

### Pattern 4: Stack Design & Iterative Structural Traversal
- **Core Idea:** Augment stack entries with state (e.g., `(val, current_min)`), simulate a stack with queues, or replace recursion with an explicit stack.
- **Short Notes & Techniques by Variety:**
  - **Min Stack:** Push `(val, min(val, stack[-1][1]))` so `getMin()` is $O(1)$ without a second stack.
  - **Stack via 1 Queue:** On `push(x)`, append `x` then rotate `len(q) - 1` elements from front to back (`q.append(q.popleft())`).
  - **Explicit Preorder Stack:** Push `right` child *before* `left` child so `left` is popped and processed first!
- **Problems:**
  - [LeetCode 155 - Min Stack (Single Stack Technique)](./LeetCode%20155%20-%20Min%20Stack%20%28Single%20Stack%20Technique%29.md) *(Medium)* — Prefix minimum invariant per node.
  - [LeetCode 225 - Implement Stack using Queues](./LeetCode%20225%20-%20Implement%20Stack%20using%20Queues.md) *(Easy)* — Rotate queue on push so newest is at front.
  - [LeetCode 114 - Flatten Binary Tree to Linked List](./LeetCode%20114%20-%20Flatten%20Binary%20Tree%20to%20Linked%20List.md) *(Medium)* — Explicit preorder stack (or Morris $O(1)$ space).
  - [LeetCode 143 - Reorder List](./LeetCode%20143%20-%20Reorder%20List.md) *(Medium)* — Stack reversal (or midpoint split + in-place reverse).

---

## 4. Quick-Reference Variety Matrix

| If You See... | Use This Technique | Key Detail |
| :--- | :--- | :--- |
| Next Greater / Smaller / Histogram | Monotonic Stack (indices) | Append sentinel `0` to flush histogram |
| Valid parens / Decode `k[str]` | Matching Stack | Push `(curr_str, k)` on `[` |
| Arithmetic `+ - * /` | Precedence Stack | `int(a / b)` for truncation toward 0 |
| Min/Max in $O(1)$ | Augmented Stack `(val, curr_min)` | Single stack, $O(1)$ all ops |

---

## 5. Cross-Chapter Bridges & Tradeoffs
- **Monotonic Stack vs. Dynamic Programming:** In *Trapping Rain Water* (LC 42) and *Longest Valid Parentheses* (LC 32), a stack processes boundaries online in one pass, while [12. Dynamic Programming](../12.%20Dynamic%20Programming/pattern.md) uses prefix/suffix arrays or DP states.
- **Stack vs. Recursion:** Every DFS/expression parser in [08. Trees](../08.%20Trees/pattern.md) and [10. Backtracking](../10.%20Backtracking/pattern.md) can be converted to an explicit stack to prevent call-stack overflow.