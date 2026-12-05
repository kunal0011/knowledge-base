# Chapter 8: Linear Transformations

> **Reference:** Gilbert Strang, *Introduction to Linear Algebra*, Ch. 8 (Sections 8.1–8.4)  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch08_transformations.py](ch08_transformations.py)

---

## 8.1 The Idea of a Linear Transformation

### Beginner's Intuition: Functions That Respect Linearity
Up to Chapter 7, everything was arrays of numbers (matrices). Chapter 8 steps back and asks: **what *is* a matrix, really?**
A **linear transformation** $T : V \to W$ is any rule/function between vector spaces (even spaces of polynomials, functions, or images!) that preserves linear combinations:

$$
T(c v + d w) = c T(v) + d T(w)
$$

**Why does this rule matter?** Because once you know what $T$ does to a **basis** $v_1, \dots, v_n$, you automatically know what $T$ does to **every** vector $v = c_1 v_1 + \dots + c_n v_n$!
- **Examples:** Rotation in $\mathbb{R}^2$, projection onto a plane, derivative $T(p) = dp/dx$ on polynomials.
- **Non-example:** Shifting $T(v) = v + [1, 0]^\top$ is **not** linear because $T(0) \neq 0$!

---

## 8.2 The Matrix of a Linear Transformation

### How to Turn *Any* Abstract Rule $T$ Into a Matrix $A$
Choose an input basis $v_1, \dots, v_n$ of $V$ and an output basis $w_1, \dots, w_m$ of $W$.
1. Apply $T$ to the first basis vector $v_1$.
2. Write $T(v_1)$ as a combination of the output basis: $T(v_1) = A_{11} w_1 + \dots + A_{m1} w_m$.
3. Put those weights $[A_{11}, \dots, A_{m1}]^\top$ into **column 1 of $A$**!
4. Repeat for $v_2, \dots, v_n$ to fill columns $2, \dots, n$.

Now, for any input vector with coordinates $c$, the output vector has coordinates $A c$!

---

## 8.3 Change of Basis & Matrix Similarity ($B = M^{-1} A M$)

### Beginner's Intuition: Same Action, Different Coordinate Grid
Suppose $T$ is "reflect across the $45^\circ$ line" (or "project onto a line"). In the standard $(x, y)$ axes, its matrix $A$ looks coupled and full of fractions.
If you rotate your coordinate axes to align with the reflection line (new basis columns of $M$), the **exact same transformation** becomes diagonal: $B = \begin{bmatrix} 1 & 0 \\ 0 & -1 \end{bmatrix}$!

How are $A$ (old basis) and $B$ (new basis $M$) related?
1. Take new coordinates $c$, convert back to standard coordinates: $M c$.
2. Apply $A$ in standard coordinates: $A M c$.
3. Convert the result back to the new basis: $M^{-1} A M c$.

$$
B = M^{-1} A M \quad (\text{Similar Matrices})
$$

Because $B$ and $A$ describe the **same linear transformation**, they share the exact same **eigenvalues, trace, determinant, and rank**!

---

## 8.4 The Pseudoinverse ($A^+ = V \Sigma^+ U^\top$)

### Beginner's Intuition: The "Best Possible" Inverse When $A^{-1}$ Doesn't Exist
If $A$ is rectangular or has a nonzero nullspace ($N(A) \neq \{0\}$), $A$ crushes some directions to $0$, so a true $A^{-1}$ is impossible.
What is the next best thing?
- On the **Row Space $C(A^\top)$**, $A$ maps $v_i \mapsto \sigma_i u_i$ invertibly ($\sigma_i > 0$). So $A^+$ maps $u_i \mapsto \frac{1}{\sigma_i} v_i$!
- On the **Left Nullspace $N(A^\top)$**, $A^+$ sends everything to **$0$**!

$$
A = U \Sigma V^\top \implies A^+ = V \Sigma^+ U^\top
$$

where $\Sigma^+$ is $n \times m$ with $\frac{1}{\sigma_1}, \dots, \frac{1}{\sigma_r}$ on the diagonal and zeros elsewhere.
When $Ax = b$ has infinitely many least-squares solutions, $x^+ = A^+ b$ automatically picks the **shortest** one (zero nullspace component)!
