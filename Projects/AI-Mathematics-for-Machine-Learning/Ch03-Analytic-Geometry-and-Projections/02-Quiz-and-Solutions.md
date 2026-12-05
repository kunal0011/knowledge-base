# Chapter 3: Quiz and Full Solutions

---

## Questions

1. **Valid Inner Product Test:** For which values of $c \in \mathbb{R}$ does $A = \begin{bmatrix} 2 & c \\ c & 8 \end{bmatrix}$ define a valid inner product $\langle x, y \rangle = x^\top A y$ on $\mathbb{R}^2$?
2. **Projection Matrix Properties:** Prove that if $P = B(B^\top B)^{-1} B^\top$ (with $B$ full column rank), then $P^2 = P$, $P^\top = P$, and $\operatorname{tr}(P) = \operatorname{rank}(B)$.
3. **Gram-Schmidt:** Apply Gram-Schmidt to $x_1 = [1, 1, 0]^\top$, $x_2 = [1, 0, 1]^\top$ to produce an orthonormal basis $(e_1, e_2)$ of $\operatorname{span}(x_1, x_2)$.
4. **Minimum Distance to a Subspace:** Find the minimum Euclidean distance from $x = [6, 0, 0]^\top$ to the subspace $U = \operatorname{span}([1, 1, 1]^\top, [0, 1, 2]^\top)$.
5. **Orthogonal Complement:** Let $U \subseteq \mathbb{R}^n$ be a subspace. Prove that $\dim(U) + \dim(U^\perp) = n$.
6. **RoPE Relative Position Property:** Using $R(\theta)^\top R(\phi) = R(\phi - \theta)$, prove why rotating query $q$ by $m\theta$ and key $k$ by $n\theta$ yields an inner product depending only on $m - n$.

---

## Full Solutions

### 1. Valid Inner Product Test
$A$ must be symmetric positive definite (Sylvester's criterion: leading principal minors $> 0$):
- $M_1 = 2 > 0$
- $M_2 = \det(A) = 16 - c^2 > 0 \iff |c| < 4$

Thus $c \in (-4, 4)$.

### 2. Projection Matrix Properties
- **Symmetry:** $P^\top = (B(B^\top B)^{-1}B^\top)^\top = B((B^\top B)^{-1})^\top B^\top = B(B^\top B)^{-1} B^\top = P$.
- **Idempotence:** $P^2 = B(B^\top B)^{-1} \underbrace{B^\top B (B^\top B)^{-1}}_{I_k} B^\top = B(B^\top B)^{-1} B^\top = P$.
- **Trace:** By cyclic invariance of trace, $\operatorname{tr}(P) = \operatorname{tr}((B^\top B)^{-1} B^\top B) = \operatorname{tr}(I_k) = k = \operatorname{rank}(B)$.

### 3. Gram-Schmidt
- $u_1 = [1, 1, 0]^\top$, $\|u_1\|_2 = \sqrt{2} \implies e_1 = \frac{1}{\sqrt{2}}[1, 1, 0]^\top$.
- $\langle x_2, e_1 \rangle = \frac{1}{\sqrt{2}}(1\cdot 1 + 0\cdot 1 + 1\cdot 0) = \frac{1}{\sqrt{2}}$.
- $u_2 = x_2 - \langle x_2, e_1 \rangle e_1 = [1, 0, 1]^\top - [\frac{1}{2}, \frac{1}{2}, 0]^\top = [\frac{1}{2}, -\frac{1}{2}, 1]^\top$.
- $\|u_2\|_2 = \sqrt{\frac{1}{4} + \frac{1}{4} + 1} = \sqrt{\frac{3}{2}} \implies e_2 = \frac{1}{\sqrt{6}}[1, -1, 2]^\top$.

### 4. Minimum Distance to a Subspace
From Worked Numerical 2, $\pi_U(x) = [5, 2, -1]^\top$ and the residual is $x - \pi_U(x) = [1, -2, 1]^\top$.
The minimum distance is $\|x - \pi_U(x)\|_2 = \sqrt{1^2 + (-2)^2 + 1^2} = \sqrt{6}$.

### 5. Orthogonal Complement
Let $B \in \mathbb{R}^{n \times k}$ have columns forming a basis of $U$, so $\dim(U) = k = \operatorname{rank}(B^\top)$.
By definition, $v \in U^\perp \iff B^\top v = 0 \iff v \in \ker(B^\top)$.
By the Rank-Nullity Theorem applied to $B^\top : \mathbb{R}^n \to \mathbb{R}^k$:

$$
\dim(U) + \dim(U^\perp) = \operatorname{rank}(B^\top) + \dim(\ker(B^\top)) = n
$$

### 6. RoPE Relative Position Property
Let $q' = R(m\theta) q$ and $k' = R(n\theta) k$. Then:

$$
\langle q', k' \rangle = (R(m\theta)q)^\top (R(n\theta)k) = q^\top R(m\theta)^\top R(n\theta) k = q^\top R((n - m)\theta) k
$$

Because $R(\alpha)^\top = R(-\alpha)$ and $R(\alpha)R(\beta) = R(\alpha + \beta)$, the dot product depends solely on the relative displacement $n - m$.
