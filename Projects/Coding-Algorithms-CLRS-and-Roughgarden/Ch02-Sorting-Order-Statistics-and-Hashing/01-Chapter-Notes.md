# Chapter 2: Sorting, Order Statistics, Heaps & Hashing (Deep Dive)

## 1. Beginner Intuition
- **Comparison Sorting Limit:** Any algorithm that learns about order solely via `<` comparisons cannot beat $\Omega(n \log n)$ in the worst case. To break $O(n \log n)$, you must use non-comparison properties (integer keys in **Counting/Radix Sort**) or ask for **less** than full sorting (**Order Statistics / Quickselect**).
- **Hashing:** Trades worst-case guarantees for $O(1)$ expected-time dictionary operations via randomization.

## 2. Core Mathematics

### 2.1 Building a Binary Heap in $O(n)$ (Not $O(n \log n)$!)
Calling `max_heapify` bottom-up from index $\lfloor n/2 \rfloor$ down to $1$:
- At height $h$, there are at most $\lceil n / 2^{h+1} \rceil$ nodes, and `max_heapify` takes $O(h)$ steps:
  $$T(n) \le \sum_{h=0}^{\lfloor \log_2 n \rfloor} \frac{n}{2^{h+1}} c h = \frac{cn}{2} \sum_{h=0}^\infty \frac{h}{2^h} = \frac{cn}{2} \cdot 2 = O(n).$$

### 2.2 Randomized Quicksort: Exact $2 n \ln n$ Expected Comparisons
Let $z_1 < z_2 < \dots < z_n$ be the sorted elements. Elements $z_i$ and $z_j$ ($i < j$) are compared **at most once**, and **if and only if** one of $\{z_i, z_j\}$ is the *first* pivot chosen from the slice $\{z_i, z_{i+1}, \dots, z_j\}$!
Since every element in that slice of size $j - i + 1$ is equally likely to be chosen first:
$$\Pr[z_i \text{ compared to } z_j] = \frac{2}{j - i + 1}.$$
By **linearity of expectation**:
$$\mathbb{E}[\text{comparisons}] = \sum_{i=1}^{n-1} \sum_{j=i+1}^n \frac{2}{j - i + 1} = \sum_{i=1}^{n-1} \sum_{k=1}^{n-i} \frac{2}{k+1} < 2n \sum_{k=1}^n \frac{1}{k} \approx 2 n \ln n.$$

### 2.3 Deterministic $O(n)$ Worst-Case Selection (Blum-Floyd-Pratt-Rivest-Tarjan)
1. Divide $n$ elements into $\lceil n/5 \rceil$ groups of $5$, find each group's median in $O(1)$.
2. Recursively find $x = \text{Select}(\text{group medians})$.
3. At least half of the $\lceil n/5 \rceil$ medians are $\ge x$, and each has $2$ elements $\ge$ it $\implies$ at least $\frac{3n}{10} - 6$ elements are $\ge x$ (and similarly $\ge \frac{3n}{10} - 6$ are $\le x$).
4. Thus the recursive call has size at most $\frac{7n}{10} + 6$:
   $$T(n) \le T(\lceil n/5 \rceil) + T(7n/10 + 6) + O(n) \implies T(n) = O(n) \quad \text{because } \frac{1}{5} + \frac{7}{10} = \frac{9}{10} < 1!$$

### 2.4 Bloom Filter Optimal $k^*$ Derivation
Minimize $f(k) = (1 - e^{-kn/m})^k \iff \ln f(k) = k \ln(1 - p)$ where $p = e^{-kn/m}$:
Differentiating w.r.t. $k$ gives $\ln(1 - p) = \frac{p \ln p}{1 - p}$, which is solved uniquely by $p = \frac{1}{2} \implies e^{-k^* n / m} = \frac{1}{2} \implies k^* = \frac{m}{n}\ln 2$.

---

## 3. Step-by-Step "Trivial" Details Explained
1. **Why does $\sum_{h=0}^\infty \frac{h}{2^h} = 2$?**
   Start from geometric series $\sum_{h=0}^\infty x^h = \frac{1}{1-x}$ for $|x| < 1$. Differentiate both sides w.r.t. $x$ and multiply by $x$: $\sum_{h=0}^\infty h x^h = \frac{x}{(1-x)^2}$. Plugging $x = 1/2$ gives $\frac{1/2}{(1/2)^2} = 2$!
2. **Why is `j - i + 1` in Quicksort's comparison probability?**
   If any pivot $z_m$ with $i < m < j$ is chosen *before* $z_i$ or $z_j$, then $z_i$ goes to the left subarray and $z_j$ goes to the right subarray — they are separated forever and will **never** be compared! They are compared iff $z_i$ or $z_j$ is the very first pivot picked from the $j - i + 1$ elements in $[i, j]$.
3. **Why groups of $5$ in Median-of-Medians instead of groups of $3$?**
   With groups of $3$, $\frac{1}{3} + \frac{2}{3} = 1$, which gives $O(n \log n)$ instead of $O(n)$! $5$ is the smallest odd group size where $\frac{1}{5} + \frac{7}{10} = 0.9 < 1$.
