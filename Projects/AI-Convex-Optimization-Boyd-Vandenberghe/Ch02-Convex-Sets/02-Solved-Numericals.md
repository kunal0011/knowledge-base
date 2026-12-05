# Chapter 2: Solved Numericals

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch02_convex_sets.py](ch02_convex_sets.py)

---

### Type 1: Separating Hyperplane Between Two Sets
**Problem:** Find a separating hyperplane $a^\top x = b$ between $C = \{x \in \mathbb{R}^2 : \|x\|_2 \le 1\}$ (unit disk) and $D = \{[3, 4]^\top\}$.

**Solution:**
The closest point in $C$ to $d = [3, 4]^\top$ ($\|d\|_2 = 5$) is $c = \frac{1}{5}[3, 4]^\top = [0.6, 0.8]^\top$.
- Normal vector: $a = d - c = [2.4, 3.2]^\top$ (or unit vector $[0.6, 0.8]^\top$).
- Midpoint between $c$ and $d$: $m = \frac{c + d}{2} = [1.8, 2.4]^\top$, with $a^\top m = 0.6(1.8) + 0.8(2.4) = 1.08 + 1.92 = 3.0$.
- Separating hyperplane: $0.6 x_1 + 0.8 x_2 = 3$ (all $x \in C$ have $a^\top x \le 1 < 3$, while $a^\top d = 5 > 3$).

---

### Type 2: Dual Cone of the Nonnegative Orthant & Second-Order Cone
**Problem:** Find the dual cone $K^*$ for (a) $K = \mathbb{R}_+^n$ and (b) Second-Order Cone $K = \{(x, t) \in \mathbb{R}^{n+1} : \|x\|_2 \le t\}$.

**Solution:**
- **(a)** $y \in (\mathbb{R}_+^n)^* \iff x^\top y \ge 0$ for all $x \ge 0$. Testing unit vectors $x = e_i$ gives $y_i \ge 0$, so $(\mathbb{R}_+^n)^* = \mathbb{R}_+^n$ (self-dual!).
- **(b)** By Cauchy-Schwarz, $x^\top y + t s \ge -\|x\|_2 \|y\|_2 + t s \ge t(s - \|y\|_2) \ge 0$ for all $\|x\|_2 \le t$ iff $\|y\|_2 \le s$. So the Second-Order Cone is also **self-dual**!
