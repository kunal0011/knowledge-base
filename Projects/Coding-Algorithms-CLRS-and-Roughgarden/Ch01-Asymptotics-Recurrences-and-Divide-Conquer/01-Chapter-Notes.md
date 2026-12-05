# Chapter 1: Asymptotics, Recurrences & Divide-and-Conquer (Deep Dive)

## 1. Beginner Intuition
Algorithm analysis asks two questions: **correctness** (does it work for *every* valid input?) and **scaling** (how do runtime and memory grow as $n \to \infty$?).
CLRS teaches three complementary tools for solving divide-and-conquer recurrences:
1. **Substitution Method** (guess the bound + prove by mathematical induction).
2. **Recursion-Tree Method** (visualize total work across all levels to form a tight guess).
3. **Master Theorem** (closed-form cookbook for $T(n) = aT(n/b) + f(n)$).

## 2. Core Mathematics

### 2.1 Asymptotic Hierarchy
$$O(1) \prec O(\log \log n) \prec O(\log n) \prec O(\sqrt{n}) \prec O(n) \prec O(n \log n) \prec O(n^2) \prec O(n^3) \prec O(2^n) \prec O(n!).$$
**Limit test:** If $\lim_{n\to\infty} \frac{f(n)}{g(n)} = c \in (0, \infty)$, then $f(n) = \Theta(g(n))$.

### 2.2 Full CLRS Master Theorem
For $T(n) = aT(n/b) + f(n)$ with $a \ge 1, b > 1$, compare $f(n)$ against the watershed function $n^{\log_b a}$:
1. **Case 1 (Leaf-heavy):** If $f(n) = O(n^{\log_b a - \epsilon})$ for some $\epsilon > 0$, then $T(n) = \Theta(n^{\log_b a})$.
2. **Case 2 (Balanced):** If $f(n) = \Theta(n^{\log_b a} \log^k n)$ for $k \ge 0$, then $T(n) = \Theta(n^{\log_b a} \log^{k+1} n)$.
3. **Case 3 (Root-heavy):** If $f(n) = \Omega(n^{\log_b a + \epsilon})$ for some $\epsilon > 0$ AND regularity $a f(n/b) \le c f(n)$ ($c < 1$), then $T(n) = \Theta(f(n))$.

### 2.3 Closest Pair of Points in $\mathbb{R}^2$ in $O(n \log n)$
Naive pairwise distance check is $O(n^2)$.
Divide-and-Conquer:
1. Sort points by $x$-coordinate ($P_x$) and $y$-coordinate ($P_y$).
2. Split at median $x^*$; recursively find $\delta_L, \delta_R$ and set $\delta = \min(\delta_L, \delta_R)$.
3. **Split Pair Check:** Only points within $x \in [x^* - \delta, x^* + \delta]$ (sorted by $y$) can form a pair closer than $\delta$. For each point in the strip, check **at most the next $7$ points** in $y$-order!
   - **Why $7$?** Any $\delta \times 2\delta$ rectangle divided into eight $\frac{\delta}{2} \times \frac{\delta}{2}$ squares can contain **at most $1$ point per square** (diagonal is $\frac{\delta}{\sqrt{2}} < \delta$), so at most $8$ points total ($7$ others)!
   - Recurrence: $T(n) = 2T(n/2) + O(n) = O(n \log n)$.

---

## 3. Step-by-Step "Trivial" Details Explained
1. **What happens in the Substitution Method when $T(n) = 2T(\lfloor n/2 \rfloor) + n$ or $T(n) = T(\lfloor n/2 \rfloor) + T(\lceil n/2 \rceil) + 1$?**
   If you guess $T(n) \le c n$ for $T(n) = 2T(n/2) + 1$, plugging in gives $2(cn/2) + 1 = cn + 1 \not\le cn$ (fails by $+1$!). **Trick (subtract a lower-order term):** Guess $T(n) \le cn - d$! Then $2(c n/2 - d) + 1 = cn - 2d + 1 \le cn - d$ whenever $d \ge 1$!
2. **When does the Master Theorem NOT apply?**
   For $T(n) = 2T(n/2) + \frac{n}{\log n}$: $n^{\log_2 2} = n$, and $\frac{n}{\log n}$ is smaller than $n$, *but* not polynomially smaller ($n^\epsilon$ factor)! Case 1 fails; the recursion tree gives $\Theta(n \log \log n)$.
3. **Why is $n^{\log_b a}$ called the "number of leaves"?**
   A recursion tree with branching factor $a$ and depth $h = \log_b n$ has $a^h = a^{\log_b n} = n^{\log_b a}$ leaves!
