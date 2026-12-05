# Chapter 2: Solved Numericals

## Numerical 1: Quickselect Partition Trace
Find the $3$rd smallest element (0-indexed $k = 2$) in $A = [7, 2, 9, 4, 1, 6]$:
1. Pick pivot `4`: partition into `L = [2, 1]` (2 elements), `pivot = 4` (at index `2`), `R = [7, 9, 6]`.
2. Since `pivot_idx == 2 == k`, return `4` immediately!

## Numerical 2: Bloom Filter Sizing & False Positive Probability
Suppose we insert $n = 1000$ keys into a Bloom filter of $m = 10{,}000$ bits ($m/n = 10$ bits/key):
- Optimal number of hash functions: $k^* = 10 \ln 2 \approx 6.93 \implies k = 7$.
- False positive probability: $(1 - e^{-7(1000)/10000})^7 = (1 - e^{-0.7})^7 = (1 - 0.49659)^7 = (0.50341)^7 \approx 0.00819$ ($0.82\%$).
