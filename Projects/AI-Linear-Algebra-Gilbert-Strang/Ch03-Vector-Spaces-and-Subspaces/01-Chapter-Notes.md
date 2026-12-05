# Chapter 3: Vector Spaces and Subspaces

> **Reference:** Gilbert Strang, *Introduction to Linear Algebra*, Ch. 3 (Sections 3.1–3.5)  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch03_subspaces.py](ch03_subspaces.py)

---

## 3.1 Spaces of Vectors & Column Space $C(A)$

### Beginner's Intuition: What Is a Vector Space vs. a Subspace?
A **vector space** (like $\mathbb{R}^2$ or $\mathbb{R}^3$) is a world where you can add any two vectors and multiply by any scalar, and **never leave that world**.
A **subspace** is a smaller flat world living *inside* $\mathbb{R}^n$ (like a line or plane through the origin) that obeys the exact same two rules:
1. If $v, w$ are in the subspace, $v + w$ must stay in it.
2. If $v$ is in the subspace, $c v$ must stay in it (which forces $0 = 0 \cdot v$ to always be inside!).

> **Quick Sanity Check:** Is the first quadrant ($x \ge 0, y \ge 0$) a subspace? **No!** Multiply $[1, 1]^\top$ by $-1$ and you get $[-1, -1]^\top$, which leaves the quadrant.

### Column Space $C(A)$
Take all linear combinations $Ax$ of the columns of $A$. That set of all reachable outputs $b$ is the **Column Space $C(A)$**.
- **The Big Question:** Does $Ax = b$ have a solution? **Yes, if and only if $b$ lives inside $C(A)$!**

---

## 3.2 The Nullspace $N(A)$: Solving $Ax = 0$ and $Rx = 0$

### Beginner's Intuition: What Is the Nullspace?
The **nullspace** $N(A)$ is the set of all vectors $x$ that $A$ crushes to zero: $Ax = 0$.
- If $A$ is invertible, the *only* vector crushed to zero is $x = 0$, so $N(A) = \{0\}$.
- If columns of $A$ are dependent (e.g. col 2 = $2 \times$ col 1), then $x = [-2, 1, 0]^\top$ gives $Ax = 0$, so $N(A)$ is a line or plane!

### How to Find $N(A)$ Every Single Time (RREF $R$)
Eliminate $A$ all the way to **Reduced Row Echelon Form ($R$)** (pivots = $1$, zeros **above and below** every pivot):
1. **Pivot columns** ($r$ of them, where $r = \operatorname{rank}(A)$) correspond to **pivot variables**.
2. **Free columns** ($n - r$ of them) have no pivot; their variables can be chosen **freely**!
3. **Special Solutions:** Set **one** free variable to $1$ and all other free variables to $0$, then read off the pivot variables from $Rx = 0$. Each special solution gives one basis vector for $N(A)$.

**Block Picture:** When pivot columns come first, $R = \begin{bmatrix} I & F \\ 0 & 0 \end{bmatrix}$. Look at $N = \begin{bmatrix} -F \\ I \end{bmatrix}$: multiplying $R N = I(-F) + F(I) = 0$! That's why the special solutions just negate the free block $F$!

---

## 3.3 The Complete Solution to $Ax = b$

Suppose $Ax = b$ is consistent (meaning zero rows of $R$ match zero entries in $d$ when reducing $[A \mid b] \to [R \mid d]$).
Why is the general solution always **$x = x_p + x_n$**?
Because if $A x_p = b$ (one particular solution) and $A x_n = 0$ (any nullspace vector), then:

$$
A(x_p + x_n) = A x_p + A x_n = b + 0 = b
$$

- **How to find $x_p$:** Set all free variables to **$0$** and read the pivot variables directly from $d$.
- **Geometric Picture:** $N(A)$ is a flat subspace through the origin; $x_p + N(A)$ shifts that entire subspace over by $x_p$ so it no longer passes through $0$.

### The Four Possible Shapes of $A \in \mathbb{R}^{m \times n}$ (Rank $r$)
| Case | Condition | What It Means Geometrically | Solutions to $Ax = b$ |
| :--- | :---: | :--- | :--- |
| **Square Invertible** | $r = m = n$ | Columns are a basis for $\mathbb{R}^n$ | Always **1** unique solution |
| **Tall (Full Column Rank)** | $r = n < m$ | $N(A) = \{0\}$, but $C(A)$ doesn't fill $\mathbb{R}^m$ | **0 or 1** (least squares if 0!) |
| **Wide (Full Row Rank)** | $r = m < n$ | $C(A) = \mathbb{R}^m$, plenty of free vars | **$\infty$** for every $b$ |
| **General Rank-Deficient** | $r < m, r < n$ | Both $N(A)$ and $N(A^\top)$ are nontrivial | **0 or $\infty$** |

---

## 3.4 Independence, Basis, and Dimension

- **Linear Independence:** No vector in the set is a combination of the others (equivalently, $Ax = 0$ has *only* $x = 0$).
- **Spanning:** The vectors can build every vector in the space.
- **Basis:** The "Goldilocks" set — **just enough** vectors to span the space, with **no extras** (linearly independent). Every basis of a subspace has the exact same number of vectors, called its **dimension**.

---

## 3.5 Dimensions of the Four Fundamental Subspaces (Part I)

Every $m \times n$ matrix $A$ of rank $r$ creates **four** subspaces — two in $\mathbb{R}^n$ (inputs) and two in $\mathbb{R}^m$ (outputs):

| Subspace | Lives In | Dimension | How to Get Its Basis (and Why!) |
| :--- | :---: | :---: | :--- |
| **Column Space $C(A)$** | $\mathbb{R}^m$ | $r$ | **Pivot columns of original $A$** *(Warning: row operations change $C(A)$! Never take columns of $R$!)* |
| **Nullspace $N(A)$** | $\mathbb{R}^n$ | $n - r$ | **$n - r$ special solutions** of $Rx = 0$ |
| **Row Space $C(A^\top)$** | $\mathbb{R}^n$ | $r$ | **First $r$ nonzero rows of $R$** *(Row operations only mix rows, so $C(R^\top) = C(A^\top)$!)* |
| **Left Nullspace $N(A^\top)$** | $\mathbb{R}^m$ | $m - r$ | **Last $m - r$ rows of $E$** where $EA = R$ *(Each row of $E$ records the row combo that produced a zero row!)* |

Notice the beautiful symmetry: $\dim C(A^\top) + \dim N(A) = r + (n - r) = n$, and $\dim C(A) + \dim N(A^\top) = r + (m - r) = m$!
