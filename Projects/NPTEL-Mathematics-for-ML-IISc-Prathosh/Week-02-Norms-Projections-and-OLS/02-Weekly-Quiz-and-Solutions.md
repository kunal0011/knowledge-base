# Week 02: Weekly Quiz & Detailed Solutions

> **Topic:** Norms, Orthogonal Projections, Normal Equations, QR & Ridge Regression  
> **Instructions:** Solve all 6 questions before expanding the solutions.

---

### Question 1
Let $P = A(A^T A)^{-1} A^T \in \mathbb{R}^{m \times m}$ be the orthogonal projection matrix onto the $r$-dimensional column space $\mathcal{C}(A)$ (where $A \in \mathbb{R}^{m \times r}$ has full column rank $r$). What is $\text{trace}(P)$?
- (A) $m$
- (B) $r$
- (C) $m - r$
- (D) $0$

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Using the cyclic property of trace $\text{tr}(XY) = \text{tr}(YX)$:

$$
\text{tr}(P) = \text{tr}\big(A(A^T A)^{-1} A^T\big) = \text{tr}\big((A^T A)^{-1} A^T A\big) = \text{tr}(I_r) = r
$$

Equivalently, $P$ has $r$ eigenvalues equal to $1$ (on $\mathcal{C}(A)$) and $m - r$ eigenvalues equal to $0$ (on $\mathcal{N}(A^T)$), so their sum is $r$.

</details>

---

### Question 2
Why does `torch.linalg.lstsq` solve $A\mathbf{x} \approx \mathbf{b}$ using **QR or SVD** instead of computing $(A^T A)^{-1} A^T \mathbf{b}$ directly?
- (A) Because $(A^T A)^{-1}$ is always slower than SVD.
- (B) Because forming $A^T A$ squares the condition number ($\kappa(A^T A) = \kappa(A)^2$), causing severe floating-point precision loss for ill-conditioned $A$.
- (C) Because $A^T A$ is never symmetric.
- (D) Because QR only works for square matrices.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
If $\kappa(A) = 10^8$ in float64 (16 digits of precision), $\kappa(A^T A) = 10^{16}$ wipes out *all* 16 digits of precision when solving Normal Equations! QR and SVD operate directly on $A$ without squaring $\kappa(A)$.

</details>

---

### Question 3 (Numerical)
Project the vector $\mathbf{b} = [4, 2, 0]^T$ orthogonally onto the unit vector $\mathbf{q} = \left[\frac{1}{\sqrt{2}}, \frac{1}{\sqrt{2}}, 0\right]^T$. What is the squared Euclidean norm $\|\mathbf{b} - \hat{\mathbf{b}}\|_2^2$ of the residual?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`2`**

**Step-by-Step Explanation:**
1. Projection $\hat{\mathbf{b}} = (\mathbf{q}^T \mathbf{b})\mathbf{q}$:

$$
\mathbf{q}^T \mathbf{b} = \frac{4}{\sqrt{2}} + \frac{2}{\sqrt{2}} + 0 = \frac{6}{\sqrt{2}} = 3\sqrt{2}
$$

$$
\hat{\mathbf{b}} = 3\sqrt{2} \begin{bmatrix} 1/\sqrt{2} \\ 1/\sqrt{2} \\ 0 \end{bmatrix} = \begin{bmatrix} 3 \\ 3 \\ 0 \end{bmatrix}
$$

2. Residual $\mathbf{e} = \mathbf{b} - \hat{\mathbf{b}} = [4 - 3, 2 - 3, 0]^T = [1, -1, 0]^T$.
3. Squared norm: $\|\mathbf{e}\|_2^2 = 1^2 + (-1)^2 + 0^2 = 2$.
*(Quick check via Pythagoras: $\|\mathbf{b}\|_2^2 = 16 + 4 = 20$, $\|\hat{\mathbf{b}}\|_2^2 = 9 + 9 = 18$, so $\|\mathbf{e}\|_2^2 = 20 - 18 = 2$!)*

</details>

---

### Question 4 (Numerical)
For $\mathbf{x} = [-3, 4, 0, -1]^T$, compute $\|\mathbf{x}\|_1$, $\|\mathbf{x}\|_2^2$, and $\|\mathbf{x}\|_\infty$.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **$\|\mathbf{x}\|_1 = 8$, $\|\mathbf{x}\|_2^2 = 26$, $\|\mathbf{x}\|_\infty = 4$**

**Step-by-Step Explanation:**
- $\|\mathbf{x}\|_1 = |-3| + |4| + |0| + |-1| = 3 + 4 + 0 + 1 = 8$.
- $\|\mathbf{x}\|_2^2 = (-3)^2 + 4^2 + 0^2 + (-1)^2 = 9 + 16 + 0 + 1 = 26$.
- $\|\mathbf{x}\|_\infty = \max(|-3|, |4|, |0|, |-1|) = 4$.

</details>

---

### Question 5
Which property holds for **every** orthogonal projection matrix $P$?
- (A) $P^2 = I$ and $\det(P) = 1$
- (B) $P^2 = P$ (idempotent) and $P^T = P$ (symmetric)
- (C) $P$ is always invertible
- (D) All eigenvalues of $P$ are strictly positive

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Projecting a vector already in $\mathcal{C}(A)$ leaves it unchanged ($P(P\mathbf{b}) = P\mathbf{b} \implies P^2 = P$), and orthogonal projection satisfies $(\mathbf{u} - P\mathbf{u}) \perp P\mathbf{v} \implies P^T = P$. Unless $P = I$, $P$ is singular (has eigenvalue $0$).

</details>

---

### Question 6
In Ridge Regression $\hat{\mathbf{x}}_{\text{ridge}} = (A^T A + \lambda I)^{-1} A^T \mathbf{b}$ with $\lambda > 0$, why is $A^T A + \lambda I$ guaranteed to be invertible even when $A$ has fewer rows than columns ($m < n$)?
- (A) Because adding $\lambda I$ shifts every eigenvalue of the positive semidefinite matrix $A^T A$ by $+\lambda > 0$, making all eigenvalues strictly positive.
- (B) Because $A^T A$ becomes a diagonal matrix.
- (C) Because $\lambda I$ cancels the column space of $A$.
- (D) Because $A$ becomes square.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(A)**

**Step-by-Step Explanation:**
For any $\mathbf{v} \neq \mathbf{0}$, $\mathbf{v}^T (A^T A + \lambda I)\mathbf{v} = \|A\mathbf{v}\|_2^2 + \lambda \|\mathbf{v}\|_2^2 \ge \lambda \|\mathbf{v}\|_2^2 > 0$. Every eigenvalue is $\ge \lambda > 0$, so $\det(A^T A + \lambda I) > 0$ and the inverse always exists!

</details>
