# Chapter 14: Bit Manipulation — Pattern Guide

> **Navigation:** [← Greedy](../13.%20Greedy/pattern.md) | [Coding Home](../README.md) | [Masterclass Index](../Coding%20-%20LeetCode%20Masterclass%20Index.md) | [Next: Advanced Data Structures →](../16.%20Advanced%20Data%20Structures/pattern.md)

---

## 1. Core Intuition & When to Reach for This Chapter

Bit Manipulation operates directly on binary representations in **$O(1)$ per word** (32/64 bits), unlocking $O(1)$ space tricks, hardware-level arithmetic, and compact **bitmask state compression** for small sets ($N \le 20$).

**Essential Bitwise Identities:**
- `x ^ x = 0`, `x ^ 0 = x` (XOR self-inverse cancellation)
- `n & (n - 1)` clears the **lowest set bit**
- `x & (-x)` isolates the **lowest set bit** (two's complement)

---

## 2. Pattern Ideation & Decision Flowchart

```mermaid
flowchart TD
    A["Bit Manipulation Problem"] --> B{"Finding unique/missing<br/>numbers?"}
    B -- "Yes" --> P1["Pattern 1: XOR Cancellation & Bit Counting"]
    A --> C{"Counting/reversing bits,<br/>AND range, or adding?"}
    C -- "Yes" --> P2["Pattern 2: Bitwise Tricks, Shifting & Adder Logic"]
    A --> D{"Encoding/validating bytes<br/>or Gray code?"}
    D -- "Yes" --> P3["Pattern 3: Bitwise Masks, Rolling Hash & Gray Code"]
    A --> E{"Small set N <= 20<br/>visited/team state?"}
    E -- "Yes" --> P4["Pattern 4: Bitmask State Space (BFS / DP)"]
```

---

## 3. Sub-Patterns, Templates & Chapter Problems

### Pattern 1: XOR Cancellation & Modulo Bit Counting
- **Core Idea:** `x ^ x = 0` cancels pairs in $O(1)$ space. For two unique numbers (`a ^ b != 0`), split the array using any set bit (`diff = xor_all & -xor_all`). When numbers appear 3 times, sum each bit position `mod 3`.
- **Problems:**
  - [LeetCode 136 - Single Number](./LeetCode%20136%20-%20Single%20Number.md) *(Easy)* — XOR all elements.
  - [LeetCode 268 - Missing Number](./LeetCode%20268%20-%20Missing%20Number.md) *(Easy)* — XOR indices `0..n` with values (or Gauss sum).
  - [LeetCode 260 - Single Number III](./LeetCode%20260%20-%20Single%20Number%20III.md) *(Medium)* — Partition via lowest set bit `xor_all & (-xor_all)`.
  - [LeetCode 137 - Single Number II](./LeetCode%20137%20-%20Single%20Number%20II.md) *(Medium)* — Per-bit sum `% 3` (or `ones, twos` state machine).

### Pattern 2: Bit Tricks, Shifting & Hardware Arithmetic
- **Core Idea:** `n & (n - 1)` iterates only over set bits; `m & n` common prefix finds range AND; `a ^ b` (sum) + `(a & b) << 1` (carry) emulates a binary adder.
- **Problems:**
  - [LeetCode 191 - Number of 1 Bits](./LeetCode%20191%20-%20Number%20of%201%20Bits.md) *(Easy)* — Brian Kernighan's `n &= n - 1`.
  - [LeetCode 338 - Counting Bits](./LeetCode%20338%20-%20Counting%20Bits.md) *(Easy)* — `dp[i] = dp[i >> 1] + (i & 1)` or `dp[i & (i - 1)] + 1`.
  - [LeetCode 190 - Reverse Bits](./LeetCode%20190%20-%20Reverse%20Bits.md) *(Easy)* — 32-step shift-and-OR (or divide-and-conquer byte swap).
  - [LeetCode 201 - Bitwise AND of Numbers Range](./LeetCode%20201%20-%20Bitwise%20AND%20of%20Numbers%20Range.md) *(Medium)* — Common binary prefix via right-shifts or `n &= n - 1`.
  - [LeetCode 371 - Sum of Two Integers](./LeetCode%20371%20-%20Sum%20of%20Two%20Integers.md) *(Medium)* — Half/full adder via `a ^ b` and `(a & b) << 1` (with 32-bit mask in Python).
  - [LeetCode 7 - Reverse Integer](./LeetCode%207%20-%20Reverse%20Integer.md) *(Medium)* — 32-bit signed overflow-safe digit reversal.
  - [LeetCode 1318 - Minimum Flips to Make a OR b Equal to c](./LeetCode%201318%20-%20Minimum%20Flips%20to%20Make%20a%20OR%20b%20Equal%20to%20c.md) *(Medium)* — Bit-by-bit truth table check.

### Pattern 3: Bitwise Masks, Rolling Hash & Gray Code
- **Core Idea:** Encode small alphabets (e.g., 4 DNA bases = 2 bits) into a sliding 20-bit integer, validate UTF-8 header bits with masks, or generate Gray codes via `i ^ (i >> 1)`.
- **Problems:**
  - [LeetCode 89 - Gray Code](./LeetCode%2089%20-%20Gray%20Code.md) *(Medium)* — `i ^ (i >> 1)` formula & mirror-reflection.
  - [LeetCode 187 - Repeated DNA Sequences](./LeetCode%20187%20-%20Repeated%20DNA%20Sequences.md) *(Medium)* — 2-bit rolling bitmask hash (`((mask << 2) | val) & ((1 << 20) - 1)`).
  - [LeetCode 393 - UTF-8 Validation](./LeetCode%20393%20-%20UTF-8%20Validation.md) *(Medium)* — Leading-bit header masking (`0xxxxxxx`, `110xxxxx`, `10xxxxxx`).

### Pattern 4: Bitmask State Space (BFS / DP)
- **Core Idea:** Represent a subset of $\le 20$ nodes/skills as an integer `mask` in `[0, 1 << N)`. Transitions become `mask | item_mask` in $O(1)$.
- **Problems:**
  - [LeetCode 847 - Shortest Path Visiting All Nodes](./LeetCode%20847%20-%20Shortest%20Path%20Visiting%20All%20Nodes.md) *(Hard)* — Multi-source BFS on `(node, visited_mask)`.
  - [LeetCode 1125 - Smallest Sufficient Team](./LeetCode%201125%20-%20Smallest%20Sufficient%20Team.md) *(Hard)* — Bitmask DP for exact skill cover.

---

## 4. Cross-Chapter Bridges & Tradeoffs
- **Bitmasking in Backtracking & Graphs:** Bitmasks accelerate N-Queens ([LC 52](../10.%20Backtracking/LeetCode%2052%20-%20N-Queens%20II.md)), Sudoku ([LC 37](../10.%20Backtracking/LeetCode%2037%20-%20Sudoku%20Solver.md)), and grid key-collection ([LC 864](../11.%20Graphs/LeetCode%20864%20-%20Shortest%20Path%20to%20Get%20All%20Keys.md)).
