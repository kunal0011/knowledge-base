# Chapter 1: Introduction to Vectors

> **Reference:** Gilbert Strang, *Introduction to Linear Algebra*, Ch. 1 (Sections 1.1–1.3)  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch01_vectors.py](ch01_vectors.py)

---

## 1.1 Vectors and Linear Combinations

### Beginner's Intuition: What Is a Vector?
Think of a vector in two ways at the same time:
1. **As a list of numbers (Algebra):** An arrow's recipe, like $v = \begin{bmatrix} 3 \\ 2 \end{bmatrix}$, meaning *"walk 3 steps East, then 2 steps North."*
2. **As an arrow from the origin (Geometry):** Starting at $(0, 0)$ and ending at $(3, 2)$. Two vectors are the same if they have the same length and direction.

### The Two Fundamental Operations
Everything in Linear Algebra is built from just **two** operations:
1. **Vector Addition ($v + w$):** Put the tail of $w$ at the tip of $v$ (head-to-tail). Algebraically, just add component by component.
2. **Scalar Multiplication ($c v$):** Stretch (if $|c| > 1$), shrink (if $|c| < 1$), or flip direction (if $c < 0$) without changing the line of the arrow.

Combine them together and you get the central idea of the entire course — a **Linear Combination**:

$$
c v + d w = c \begin{bmatrix} v_1 \\ v_2 \end{bmatrix} + d \begin{bmatrix} w_1 \\ w_2 \end{bmatrix} = \begin{bmatrix} c v_1 + d w_1 \\ c v_2 + d w_2 \end{bmatrix}
$$

### Geometric Picture: What Do *All* Linear Combinations Look Like?
Imagine you are allowed to pick *any* scalars $c, d, e \in \mathbb{R}$:
- **1 vector ($c u$):** Moving forward and backward along $u$ traces an infinite **line** through $(0, 0, 0)$ (assuming $u \neq 0$).
- **2 vectors ($c u + d v$):** If $u$ and $v$ point in different directions, combining them lets you reach any point on a flat **plane** through $(0, 0, 0)$. *(If $v$ is just a multiple of $u$, you are still stuck on that 1D line!)*
- **3 vectors ($c u + d v + e w$):** If $w$ points *off* the plane of $u$ and $v$, you can now reach **every point in 3D space $\mathbb{R}^3$**!

> **Common Beginner Misconception:** *"Linear combinations must pass through the origin."* Yes! Because setting $c = d = 0$ always gives the zero vector $0$. A plane that does *not* pass through $(0,0,0)$ is an *affine* plane, not a vector subspace.

---

## 1.2 Lengths and Dot Products

### Why Do We Need the Dot Product?
Addition and scaling never let two vectors *interact* to produce a single number measuring alignment. The **dot product** does exactly that:

$$
v \cdot w = v^\top w = v_1 w_1 + v_2 w_2 + \dots + v_n w_n
$$

Think of $v \cdot w$ as **"how much does $v$ point in the same direction as $w$?"**
- If $v \cdot w > 0$: they point generally the **same way** (acute angle $< 90^\circ$).
- If $v \cdot w = 0$: they are **perpendicular / orthogonal** ($90^\circ$) — zero overlap in direction!
- If $v \cdot w < 0$: they point generally **opposite ways** (obtuse angle $> 90^\circ$).

### Length (Norm) & Unit Vectors
Dotting a vector with itself measures its squared length (Pythagoras in $n$ dimensions!):

$$
\|v\| = \sqrt{v \cdot v} = \sqrt{v_1^2 + v_2^2 + \dots + v_n^2}
$$

To keep *only* the direction of $v$ and strip away its length, divide by $\|v\|$ to make a **unit vector** $u = \frac{v}{\|v\|}$ (which always has $\|u\| = 1$).

### Angles & Two Famous Inequalities
Using the Law of Cosines on the triangle formed by $v, w, v - w$, one can prove:

$$
\cos \theta = \frac{v \cdot w}{\|v\| \|w\|} = u_v \cdot u_w
$$

Because $|\cos\theta| \le 1$ and the shortest path between two points is a straight line, we immediately get:
1. **Cauchy-Schwarz Inequality:** $|v \cdot w| \le \|v\| \|w\|$ (equality only when $v$ and $w$ lie on the same line).
2. **Triangle Inequality:** $\|v + w\| \le \|v\| + \|w\|$ (going directly along $v + w$ is never longer than walking $v$ then $w$).

---

## 1.3 Matrices: $Ax$ as a Recipe for Combining Columns

### Beginner's Intuition: Don't Just Multiply Rows!
Most beginners are taught to compute $Ax$ by taking dot products of **rows** of $A$ with $x$. Strang urges you to see the **Column Picture** first, because it unlocks all of linear algebra:

If $A = [u \mid v \mid w]$ has three columns $u, v, w$ and $x = \begin{bmatrix} x_1 \\ x_2 \\ x_3 \end{bmatrix}$, then:

$$
A x = x_1 u + x_2 v + x_3 w
$$

**Why is this so important?**
When someone asks *"Solve $Ax = b$"*, they are really asking:
> *"Can I mix $x_1$ parts of column 1, $x_2$ parts of column 2, and $x_3$ parts of column 3 to build the target vector $b$?"*

### Concrete Example: Discrete Calculus (Difference Matrix vs. Sum Matrix)
Look at the $3 \times 3$ **backward difference matrix** $A$:

$$
A x = \begin{bmatrix} 1 & 0 & 0 \\ -1 & 1 & 0 \\ 0 & -1 & 1 \end{bmatrix} \begin{bmatrix} x_1 \\ x_2 \\ x_3 \end{bmatrix} = \begin{bmatrix} x_1 \\ x_2 - x_1 \\ x_3 - x_2 \end{bmatrix} = b
$$

How do you undo differences ($b_1 = x_1, \, b_2 = x_2 - x_1, \, b_3 = x_3 - x_2$) to recover $x$? You **sum** them!
- $x_1 = b_1$
- $x_2 = b_1 + b_2$
- $x_3 = b_1 + b_2 + b_3$

That cumulative sum is literally $x = A^{-1} b = \begin{bmatrix} 1 & 0 & 0 \\ 1 & 1 & 0 \\ 1 & 1 & 1 \end{bmatrix} b$. Differences and sums are inverses — just like derivatives and integrals!

### When Can $Ax = b$ Fail? (Dependence vs. Independence)
Suppose column 3 of a matrix is just column 1 + column 2 ($w = u + v$). Then $u, v, w$ all lie on the **same flat 2D plane**.
- Any $b$ *outside* that plane is **impossible** to reach (no solution!).
- Even worse, $1 u + 1 v - 1 w = 0$, so $A \begin{bmatrix} 1 \\ 1 \\ -1 \end{bmatrix} = 0$. Adding any multiple of $[1, 1, -1]^\top$ to a solution gives infinitely many solutions. Such a matrix is **singular** (no inverse).
