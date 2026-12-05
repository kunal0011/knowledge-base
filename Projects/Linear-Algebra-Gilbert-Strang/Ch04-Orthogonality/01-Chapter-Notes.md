# Chapter 4: Orthogonality

> **Reference:** Gilbert Strang, *Introduction to Linear Algebra*, Ch. 4 (Sections 4.1–4.4)  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch04_orthogonality.py](ch04_orthogonality.py)

---

## 4.1 Orthogonality of the Four Subspaces (Fundamental Theorem Part II)

### Beginner's Intuition: Why Are Rows Perpendicular to the Nullspace?
Look at what the equation $Ax = 0$ actually says in the **Row Picture**:
Every row of $A$ dotted with $x$ equals $0$! That means **$x$ is perpendicular to every row of $A$**, and therefore perpendicular to every linear combination of the rows!

- **In $\mathbb{R}^n$ (Inputs):** The Row Space $C(A^\top)$ and Nullspace $N(A)$ meet at a $90^\circ$ angle ($C(A^\top) \perp N(A)$), and their dimensions add up to $n$: they are **orthogonal complements**.
- **In $\mathbb{R}^m$ (Outputs):** Apply the exact same logic to $A^\top y = 0$: the Column Space $C(A)$ and Left Nullspace $N(A^\top)$ are **orthogonal complements** ($C(A) \perp N(A^\top)$).

**The Big Picture of $Ax = b$:** Every input $x$ splits into $x_{\text{row}} + x_{\text{null}}$. $A$ kills $x_{\text{null}}$ ($A x_{\text{null}} = 0$) and maps $x_{\text{row}}$ **one-to-one** onto $C(A)$!

---

## 4.2 Projections

### Beginner's Intuition: Finding the Closest Point
Suppose you are standing at point $b$ in 3D space and want to find the **closest point $p$** on a line (along $a$) or on a flat plane ($C(A)$).
Geometrically, the shortest path from $b$ to the subspace is **straight down at $90^\circ$**! That means the error vector $e = b - p$ must be **perpendicular** to the subspace.

1. **Projection onto a 1D line $a$:**
   We want $p = \hat{x} a$ such that $a \perp (b - \hat{x} a)$:

$$
a^\top (b - \hat{x} a) = 0 \implies a^\top b - \hat{x} (a^\top a) = 0 \implies \hat{x} = \frac{a^\top b}{a^\top a}
$$

   The projection matrix is $P = \frac{a a^\top}{a^\top a}$ (a rank-1 matrix!).

2. **Projection onto a $k$-D subspace $C(A)$:**
   We want $p = A\hat{x}$ such that the error $e = b - A\hat{x}$ is perpendicular to **every** column of $A$ (meaning $e \in N(A^\top)$):

$$
A^\top (b - A\hat{x}) = 0 \implies A^\top A \hat{x} = A^\top b \implies \hat{x} = (A^\top A)^{-1} A^\top b
$$

   Multiplying by $A$ gives the projection $p = A\hat{x} = P b$, where:

$$
P = A (A^\top A)^{-1} A^\top
$$

> **Two Quick Checks for Any Projection Matrix $P$:**
> 1. $P^\top = P$ (symmetric).
> 2. $P^2 = P$ (projecting an already-projected vector a second time leaves it unchanged!).

---

## 4.3 Least Squares Approximations

### Why Does Least Squares Exist?
In real-world data, you often have $m = 100$ noisy measurements and only $n = 2$ unknowns (like fitting a line $y = C + Dt$). You have $100$ equations for $2$ unknowns — $Ax = b$ has **no exact solution** because $b$ is outside the 2D plane $C(A)$!

Instead of giving up, we replace $b$ with its closest shadow $p = A\hat{x}$ in $C(A)$, minimizing the **sum of squared errors** $\|Ax - b\|^2 = \|e\|^2$:

$$
A^\top A \hat{x} = A^\top b \quad (\text{Normal Equations})
$$

**Why is $A^\top A$ invertible?** Because as long as the columns of $A$ are linearly independent ($N(A) = \{0\}$), $x^\top (A^\top A) x = \|Ax\|^2 > 0$ for all $x \neq 0$, so $N(A^\top A) = \{0\}$!

---

## 4.4 Orthonormal Bases and Gram-Schmidt ($A = QR$)

### Why Are Orthonormal Columns $Q$ So Nice?
Suppose our basis vectors $q_1, \dots, q_n$ all have length $1$ and are perpendicular to each other ($Q^\top Q = I$).
Look what happens to the messy Normal Equations $A^\top A \hat{x} = A^\top b$ when $A$ is replaced by $Q$:

$$
Q^\top Q \hat{x} = Q^\top b \implies I \hat{x} = Q^\top b \implies \hat{x} = Q^\top b
$$

**No matrix inversion needed!** Each coordinate $\hat{x}_i = q_i^\top b$ is just a single dot product, and $P = Q Q^\top$.

### How Gram-Schmidt Builds $Q$ from Any $A$
Suppose you have 2 independent vectors $a, b$ that aren't perpendicular. How do you make $b$ perpendicular to $a$?
**Subtract $b$'s shadow (projection) along $a$!** What's left ($B_{\perp} = b - \frac{a^\top b}{a^\top a} a$) is guaranteed to be at $90^\circ$ to $a$. Then divide each vector by its length to get unit vectors $q_1, q_2$.
Writing the original columns as combinations of $q_1, q_2, \dots$ gives **$A = Q R$**, where $R = Q^\top A$ is upper triangular. Then Least Squares becomes simply $R\hat{x} = Q^\top b$!
