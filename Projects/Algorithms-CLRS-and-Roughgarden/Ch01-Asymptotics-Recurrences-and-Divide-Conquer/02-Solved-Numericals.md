# Chapter 1: Solved Numericals

## Numerical 1: Applying the Master Theorem
1. **MergeSort:** $T(n) = 2T(n/2) + O(n)$. Here $a=2, b=2, d=1 \implies b^d = 2^1 = 2 = a \implies T(n) = \Theta(n \log n)$.
2. **Binary Search:** $T(n) = 1T(n/2) + O(1)$. Here $a=1, b=2, d=0 \implies b^d = 2^0 = 1 = a \implies T(n) = \Theta(\log n)$.
3. **Strassen's Matrix Multiply:** $T(n) = 7T(n/2) + O(n^2)$. Here $a=7, b=2, d=2 \implies b^d = 4 < 7 = a \implies T(n) = \Theta(n^{\log_2 7}) \approx \Theta(n^{2.807})$.

## Numerical 2: Counting Inversions via MergeSort
Array $A = [2, 4, 1, 3, 5]$:
- Pairs $(i < j)$ with $A[i] > A[j]$: $(2,1), (4,1), (4,3) \implies 3$ inversions.
- Split $L = [2, 4]$, $R = [1, 3, 5]$ (0 internal inversions in each).
- Merge:
  - Pick `1` from $R$: smaller than $[2, 4]$ ($+2$ inversions).
  - Pick `2` from $L$.
  - Pick `3` from $R$: smaller than $[4]$ ($+1$ inversion).
  - Pick `4` from $L$, `5` from $R$.
- Total inversions $= 2 + 1 = 3$.
