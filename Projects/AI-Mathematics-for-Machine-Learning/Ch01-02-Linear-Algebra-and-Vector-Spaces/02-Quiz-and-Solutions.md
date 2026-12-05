# Chapters 1–2: Quiz and Full Solutions

---

## Questions

1. **Affine Solution Set:** Let $A \in \mathbb{R}^{3 \times 5}$ have $\operatorname{rank}(A) = 2$, and suppose $Ax_1 = b$ and $Ax_2 = b$ for $x_1 \neq x_2$. What is the dimension of the solution set $\{x \in \mathbb{R}^5 : Ax = b\}$? Is it a vector subspace of $\mathbb{R}^5$?
2. **Subspace Test:** Determine whether $U = \{ x \in \mathbb{R}^3 : x_1 + 2x_2 - x_3 = 0 \text{ and } x_1 x_2 = 0 \}$ is a vector subspace of $\mathbb{R}^3$.
3. **Rank Bound:** Prove that for any $A \in \mathbb{R}^{m \times k}$ and $B \in \mathbb{R}^{k \times n}$, $\operatorname{rank}(AB) \le \min(\operatorname{rank}(A), \operatorname{rank}(B))$.
4. **Linear Independence Check:** For which values of $\alpha \in \mathbb{R}$ are the vectors $v_1 = [1, 2, 1]^\top$, $v_2 = [2, 5, \alpha]^\top$, $v_3 = [1, 3, 2]^\top$ linearly dependent?
5. **Change of Basis:** A linear map $\Phi : \mathbb{R}^2 \to \mathbb{R}^2$ has standard matrix $A = \begin{bmatrix} 1 & 2 \\ 2 & 1 \end{bmatrix}$. Compute its matrix in the orthonormal basis $b_1 = \frac{1}{\sqrt{2}}[1, 1]^\top$, $b_2 = \frac{1}{\sqrt{2}}[1, -1]^\top$.
6. **Left Inverse vs. Right Inverse:** Suppose $A \in \mathbb{R}^{5 \times 3}$ has $\operatorname{rank}(A) = 3$. Does $A$ have a left inverse, a right inverse, both, or neither? Construct the explicit left inverse when $A$ has full column rank.

---

## Full Solutions

### 1. Affine Solution Set
By the Rank-Nullity Theorem, $\dim(\ker(A)) = 5 - \operatorname{rank}(A) = 5 - 2 = 3$. Because $x_1$ is a particular solution, the solution set is the $3$-dimensional affine subspace $x_1 + \ker(A)$. It is a vector subspace **if and only if** $b = 0$ (otherwise $0 \notin \{x : Ax = b\}$).

### 2. Subspace Test
**No.** $u = [0, 1, 2]^\top \in U$ (since $0 + 2 - 2 = 0$ and $0 \cdot 1 = 0$) and $w = [1, 0, 1]^\top \in U$ (since $1 + 0 - 1 = 0$ and $1 \cdot 0 = 0$). However, $u + w = [1, 1, 3]^\top$ has $(u+w)_1 (u+w)_2 = 1 \cdot 1 = 1 \neq 0$, so $u + w \notin U$.

### 3. Rank Bound
Every column of $AB$ is a linear combination of columns of $A$, so $\operatorname{Im}(AB) \subseteq \operatorname{Im}(A)$, giving $\operatorname{rank}(AB) \le \operatorname{rank}(A)$. Applying the same argument to $(AB)^\top = B^\top A^\top$ gives $\operatorname{rank}(AB) = \operatorname{rank}(B^\top A^\top) \le \operatorname{rank}(B^\top) = \operatorname{rank}(B)$. Combining both yields $\operatorname{rank}(AB) \le \min(\operatorname{rank}(A), \operatorname{rank}(B))$.

### 4. Linear Independence Check
Form $M = [v_1 \mid v_2 \mid v_3]$ and row-reduce:

$$
\begin{bmatrix} 1 & 2 & 1 \\ 2 & 5 & 3 \\ 1 & \alpha & 2 \end{bmatrix}
\xrightarrow{\substack{R_2 \leftarrow R_2 - 2R_1 \\ R_3 \leftarrow R_3 - R_1}}
\begin{bmatrix} 1 & 2 & 1 \\ 0 & 1 & 1 \\ 0 & \alpha - 2 & 1 \end{bmatrix}
\xrightarrow{R_3 \leftarrow R_3 - (\alpha - 2)R_2}
\begin{bmatrix} 1 & 2 & 1 \\ 0 & 1 & 1 \\ 0 & 0 & 3 - \alpha \end{bmatrix}
$$

The vectors are linearly dependent iff the third pivot vanishes, i.e., $\alpha = 3$.

### 5. Change of Basis
Let $P = \frac{1}{\sqrt{2}} \begin{bmatrix} 1 & 1 \\ 1 & -1 \end{bmatrix}$. Since $P$ is symmetric and orthogonal, $P^{-1} = P^\top = P$.

$$
\tilde{A} = P^\top A P = \frac{1}{2} \begin{bmatrix} 1 & 1 \\ 1 & -1 \end{bmatrix} \begin{bmatrix} 1 & 2 \\ 2 & 1 \end{bmatrix} \begin{bmatrix} 1 & 1 \\ 1 & -1 \end{bmatrix} = \frac{1}{2} \begin{bmatrix} 3 & 3 \\ -1 & 1 \end{bmatrix} \begin{bmatrix} 1 & 1 \\ 1 & -1 \end{bmatrix} = \begin{bmatrix} 3 & 0 \\ 0 & -1 \end{bmatrix}
$$

### 6. Left Inverse vs. Right Inverse
Since $A \in \mathbb{R}^{5 \times 3}$ has full column rank $3$, $\ker(A) = \{0\}$ (injective) and $A^\top A \in \mathbb{R}^{3 \times 3}$ is invertible.
- **Left inverse exists:** $A_{\text{left}}^{-1} = (A^\top A)^{-1} A^\top$, since $(A^\top A)^{-1} A^\top A = I_3$.
- **No right inverse exists:** $\operatorname{rank}(AR) \le \operatorname{rank}(A) = 3 < 5$, so $AR$ can never equal $I_5$.
