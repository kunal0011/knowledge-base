# Chapter 3: Solved Numericals

## Numerical 1: 0/1 Knapsack Table Trace
Capacity $W = 5$, items: `(w=2, v=3)`, `(w=3, v=4)`, `(w=4, v=5)`.
- Start: `dp = [0, 0, 0, 0, 0, 0]` (for $c = 0..5$).
- Item 1 `(w=2, v=3)`: `dp = [0, 0, 3, 3, 3, 3]`.
- Item 2 `(w=3, v=4)`: `dp[5] = max(3, 4 + dp[2]) = 7`, `dp[4] = max(3, 4 + dp[1]) = 4`, `dp[3] = max(3, 4 + 0) = 4` $\implies$ `dp = [0, 0, 3, 4, 4, 7]`.
- Item 3 `(w=4, v=5)`: `dp[5] = max(7, 5 + dp[1]) = 7`, `dp[4] = max(4, 5 + 0) = 5` $\implies$ `dp = [0, 0, 3, 4, 5, 7]`.
Optimal value: $7$ (items 1 & 2, total weight $2+3=5$).

## Numerical 2: Huffman Average Code Length
Symbols with probabilities $[0.45, 0.25, 0.15, 0.15]$:
1. Merge $0.15 + 0.15 = 0.30$.
2. Merge $0.25 + 0.30 = 0.55$.
3. Merge $0.45 + 0.55 = 1.00$.
Codeword lengths: $[1, 2, 3, 3]$.
Average length $= 0.45(1) + 0.25(2) + 0.15(3) + 0.15(3) = 0.45 + 0.50 + 0.45 + 0.45 = 1.85$ bits/symbol.
