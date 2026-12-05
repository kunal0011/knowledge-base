# Chapter 1: Solved Numericals

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch01_intro.py](ch01_intro.py)

---

### Type 1: Identifying Convex vs. Non-Convex Problems
**Problem:** Classify each as Least Squares, LP, general Convex, or Non-convex:
1. $\min_x \|Ax - b\|_2^2$
2. $\min_x 3x_1 - 2x_2$ s.t. $x_1 + x_2 \le 4, \; x_1 \ge 0$
3. $\min_x x_1^2 + x_2^2$ s.t. $x_1^2 + x_2^2 = 1$

**Solution:**
1. **Least Squares** (also convex QP).
2. **Linear Program (LP)** (linear objective + linear inequalities).
3. **Non-convex!** Even though $x_1^2 + x_2^2$ is convex, the **equality** constraint $x_1^2 + x_2^2 = 1$ (a circle) is **not** a convex set (the midpoint of $(1, 0)$ and $(-1, 0)$ is $(0, 0)$, which is not on the circle!).

---

### Type 2: Recognizing Hidden Convexity (Log-Transform)
**Problem:** Show that $\min_{x > 0} x_1^{-1} x_2^2$ s.t. $x_1 x_2 \ge 4$ can be turned into a Linear Program!

**Solution:**
Substitute $y_1 = \ln x_1, y_2 = \ln x_2$ (so $x_i = e^{y_i}$):
- Minimizing $e^{-y_1 + 2y_2}$ is equivalent to minimizing its log: $-y_1 + 2y_2$.
- Constraint $e^{y_1 + y_2} \ge 4 \iff y_1 + y_2 \ge \ln 4$.
Now both objective and constraint are **linear** in $(y_1, y_2)$! (This is **Geometric Programming**.)
