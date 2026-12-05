# Chapter 2: Convex Sets

> **Reference:** Boyd & Vandenberghe, *Convex Optimization*, Ch. 2  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch02_convex_sets.py](ch02_convex_sets.py)

---

## 2.1 Affine Sets, Convex Sets & Cones

### Beginner's Intuition: Lines, Line Segments, and Rays
1. **Affine Set:** Contains the entire **infinite line** through any two points $x_1, x_2 \in C$: $\theta x_1 + (1 - \theta) x_2 \in C$ for all $\theta \in \mathbb{R}$. *(Example: solution set $\{x : Ax = b\}$!)*
2. **Convex Set:** Contains the **line segment** between any two points: $\theta x_1 + (1 - \theta) x_2 \in C$ for $\theta \in [0, 1]$. *(No dents, no holes!)*
3. **Convex Cone:** Closed under **non-negative** linear combinations: $\theta_1 x_1 + \theta_2 x_2 \in C$ for $\theta_1, \theta_2 \ge 0$ (rays from the origin + convex!).

---

## 2.2 Important Convex Sets

- **Hyperplane:** $\{x : a^\top x = b\}$ ($a \neq 0$) — a flat $(n-1)$-D wall with normal vector $a$.
- **Halfspace:** $\{x : a^\top x \le b\}$ — everything on one side of the wall (convex, not affine).
- **Polyhedron:** Finite intersection of halfspaces & hyperplanes: $\{x : Ax \preceq b, \; Cx = d\}$.
- **Euclidean Ball & Ellipsoid:** $\{x : \|x - x_c\|_2 \le r\}$ and $\{x : (x - x_c)^\top P^{-1} (x - x_c) \le 1\}$ ($P \succ 0$).
- **Positive Semidefinite (PSD) Cone $\mathbb{S}_+^n$:** All symmetric $n \times n$ matrices $X = X^\top$ with $v^\top X v \ge 0$ for all $v \in \mathbb{R}^n$.

---

## 2.3 Operations Preserving Convexity

How do we prove a complicated set is convex without checking line segments by hand?
1. **Intersection:** Any intersection (even infinite!) of convex sets is convex. *(That's why $\mathbb{S}_+^n = \bigcap_{v} \{X : v^\top X v \ge 0\}$ is immediately convex!)*
2. **Affine Maps ($f(x) = Ax + b$):** Both images $f(C)$ and inverse images $f^{-1}(D)$ of convex sets are convex.
3. **Perspective Function ($P(x, t) = x / t$ for $t > 0$):** Maps convex sets to convex sets!

---

## 2.4 Separating & Supporting Hyperplanes, and Dual Cones

- **Separating Hyperplane Theorem:** If two convex sets $C$ and $D$ do not overlap ($C \cap D = \emptyset$), there is a flat wall $a^\top x = b$ placing $C$ on one side ($a^\top x \le b$) and $D$ on the other ($a^\top x \ge b$). *(This is the geometric heart of SVMs and Strong Duality!)*
- **Supporting Hyperplane Theorem:** At any boundary point $x_0$ of a convex set $C$, there is a tangent wall $a^\top(x - x_0) \le 0$ for all $x \in C$.
- **Dual Cone:** $K^* = \{y : x^\top y \ge 0 \text{ for all } x \in K\}$ (all vectors making an acute/right angle with every vector in $K$). Notably, $\mathbb{S}_+^n$ is **self-dual** ($(\mathbb{S}_+^n)^* = \mathbb{S}_+^n$)!

---

## 2.5 Step-by-Step "Trivial" Details Explained

- **Why is the PSD cone $\mathbb{S}_+^n$ a convex cone?**
  If $A, B \in \mathbb{S}_+^n$ and $\theta_1, \theta_2 \ge 0$, then for any vector $v \in \mathbb{R}^n$:

$$
v^\top (\theta_1 A + \theta_2 B) v = \theta_1 \underbrace{(v^\top A v)}_{\ge 0} + \theta_2 \underbrace{(v^\top B v)}_{\ge 0} \ge 0
$$

  So $\theta_1 A + \theta_2 B \in \mathbb{S}_+^n$!
- **Why does $a^\top x = b$ have $a$ as its normal (perpendicular) vector?**
  Pick any two points $x_1, x_2$ on the hyperplane, so $a^\top x_1 = b$ and $a^\top x_2 = b$. Subtract them: $a^\top (x_1 - x_2) = 0$! So $a$ is perpendicular to every vector lying inside the hyperplane!
