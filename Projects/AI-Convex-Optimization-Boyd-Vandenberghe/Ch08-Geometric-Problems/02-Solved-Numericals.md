# Chapter 8: Solved Numericals

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch08_geometry.py](ch08_geometry.py)

---

### Type 1: Projection onto Hyperplane, Halfspace & Probability Simplex
**Problem:** Project $x_0 = [4, 5]^\top$ onto (a) hyperplane $x_1 + 2x_2 = 4$ and (b) probability simplex $\{x \ge 0 : x_1 + x_2 = 1\}$.

**Solution:**
- **(a) Hyperplane ($a = [1, 2]^\top, b = 4$):**
  $a^\top x_0 = 4 + 10 = 14$, $\|a\|_2^2 = 1 + 4 = 5$.
  $\Pi_C(x_0) = \begin{bmatrix} 4 \\ 5 \end{bmatrix} + \frac{4 - 14}{5} \begin{bmatrix} 1 \\ 2 \end{bmatrix} = \begin{bmatrix} 4 \\ 5 \end{bmatrix} - \begin{bmatrix} 2 \\ 4 \end{bmatrix} = \begin{bmatrix} 2 \\ 1 \end{bmatrix}$. (Check: $2 + 2(1) = 4$!)
- **(b) Probability Simplex:** Solution has form $\max(x_{0,i} - \nu, 0)$ summing to $1$:
  Try both positive: $(4 - \nu) + (5 - \nu) = 1 \implies 9 - 2\nu = 1 \implies \nu = 4$.
  Check: $x^* = [\max(0, 0), \max(1, 0)]^\top = [0, 1]^\top$!

---

### Type 2: Hard-Margin SVM via Convex Hull Distance
**Problem:** Class $+1$: $\{(2, 0), (2, 2)\}$; Class $-1$: $\{(0, 0)\}$. Find the max-margin hyperplane $a^\top x - b = 0$.

**Solution:**
The closest point in $\operatorname{conv}((2, 0), (2, 2))$ to $(0, 0)$ is $(2, 0)$.
The segment from $(0, 0)$ to $(2, 0)$ has midpoint $(1, 0)$ and direction $[2, 0]^\top$.
Normalizing so $a^\top(2, 0) - b = 1$ and $a^\top(0, 0) - b = -1$ gives $b = 1, a = [1, 0]^\top$, i.e. $x_1 = 1$, margin $\frac{1}{\|a\|_2} = 1$.
