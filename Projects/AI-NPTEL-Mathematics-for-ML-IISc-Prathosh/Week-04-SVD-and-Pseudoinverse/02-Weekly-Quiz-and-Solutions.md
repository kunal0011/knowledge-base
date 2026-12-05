# Week 04: Weekly Quiz & Detailed Solutions

> **Topic:** SVD, Eckart-Young-Mirsky, Norms, and Moore-Penrose Pseudoinverse  
> **Instructions:** Solve all 6 questions before expanding the solutions.

---

### Question 1
Let $A \in \mathbb{R}^{m \times n}$ have non-zero singular values $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_r > 0$. What are the non-zero eigenvalues of $A^T A$?
- (A) $\sigma_1, \dots, \sigma_r$
- (B) $\sigma_1^2, \dots, \sigma_r^2$
- (C) $\sqrt{\sigma_1}, \dots, \sqrt{\sigma_r}$
- (D) $\pm \sigma_1, \dots, \pm \sigma_r$

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
From $A = U\Sigma V^T$, we get $A^T A = V (\Sigma^T \Sigma) V^T$. Thus $A^T A$ is orthogonally diagonalizable with eigenvalues $\sigma_i^2$ (and $n - r$ zero eigenvalues).

</details>

---

### Question 2 (Numerical)
A $5 \times 4$ matrix $A$ has singular values $\sigma_1 = 8, \sigma_2 = 6, \sigma_3 = 2, \sigma_4 = 0$. Compute:
1. $\text{rank}(A)$
2. $\|A\|_2$ (spectral norm)
3. $\|A\|_F^2$ (squared Frobenius norm)
4. Minimum Frobenius error $\min_{\text{rank}(B) \le 1} \|A - B\|_F$

<details>
<summary>Show Solution</summary>

**Correct Answer:** **$\text{rank}(A) = 3$, $\|A\|_2 = 8$, $\|A\|_F^2 = 104$, $\min \|A - B\|_F = \sqrt{40} \approx 6.3246$**

**Step-by-Step Explanation:**
1. Number of strictly positive singular values is $3 \implies \text{rank}(A) = 3$.
2. $\|A\|_2 = \sigma_1 = 8$.
3. $\|A\|_F^2 = \sigma_1^2 + \sigma_2^2 + \sigma_3^2 = 8^2 + 6^2 + 2^2 = 64 + 36 + 4 = 104$.
4. By Eckart-Young-Mirsky, $\min_{\text{rank}(B)\le 1} \|A - B\|_F = \sqrt{\sigma_2^2 + \sigma_3^2} = \sqrt{36 + 4} = \sqrt{40} \approx 6.3246$.

</details>

---

### Question 3 (Numerical)
Find the Moore-Penrose pseudoinverse $A^+$ of the rank-1 matrix $A = \begin{bmatrix} 2 & 4 \\ 1 & 2 \end{bmatrix}$? *(Hint: write $A = \mathbf{u}\mathbf{v}^T$ or use $A^+ = \frac{1}{\|\mathbf{u}\|_2^2 \|\mathbf{v}\|_2^2} \mathbf{v}\mathbf{u}^T$.)*

<details>
<summary>Show Solution</summary>

**Correct Answer:** **$A^+ = \frac{1}{25} \begin{bmatrix} 2 & 1 \\ 4 & 2 \end{bmatrix} = \begin{bmatrix} 0.08 & 0.04 \\ 0.16 & 0.08 \end{bmatrix}$**

**Step-by-Step Explanation:**
Factor $A = \begin{bmatrix} 2 \\ 1 \end{bmatrix} \begin{bmatrix} 1 & 2 \end{bmatrix} = \tilde{\mathbf{u}} \tilde{\mathbf{v}}^T$.
Here $\|\tilde{\mathbf{u}}\|_2 = \sqrt{2^2 + 1^2} = \sqrt{5}$ and $\|\tilde{\mathbf{v}}\|_2 = \sqrt{1^2 + 2^2} = \sqrt{5}$, so the single non-zero singular value is $\sigma_1 = \|\tilde{\mathbf{u}}\|_2 \|\tilde{\mathbf{v}}\|_2 = \sqrt{5}\sqrt{5} = 5$, with unit vectors $\mathbf{u}_1 = \tilde{\mathbf{u}}/\sqrt{5}$ and $\mathbf{v}_1 = \tilde{\mathbf{v}}/\sqrt{5}$.
Thus:

$$
A^+ = \frac{1}{\sigma_1}\mathbf{v}_1\mathbf{u}_1^T = \frac{1}{5} \left(\frac{\tilde{\mathbf{v}}}{\sqrt{5}}\right)\left(\frac{\tilde{\mathbf{u}}^T}{\sqrt{5}}\right) = \frac{1}{25} \tilde{\mathbf{v}}\tilde{\mathbf{u}}^T = \frac{1}{25} A^T = \frac{1}{25}\begin{bmatrix} 2 & 1 \\ 4 & 2 \end{bmatrix}
$$

</details>

---

### Question 4
For an **underdetermined** consistent linear system $A\mathbf{x} = \mathbf{b}$ ($m < n$, infinitely many solutions), which particular solution does $\hat{\mathbf{x}} = A^+ \mathbf{b}$ select?
- (A) A sparse solution with minimum $\|\mathbf{x}\|_1$
- (B) The unique solution with **minimum Euclidean norm** $\|\mathbf{x}\|_2$ (lying strictly in $\mathcal{C}(A^T)$)
- (C) The solution with maximum $\|\mathbf{x}\|_2$
- (D) A random vector in $\mathcal{N}(A)$

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Every solution has the form $\mathbf{x} = \mathbf{x}_{\text{row}} + \mathbf{x}_{\text{null}}$ with $\mathbf{x}_{\text{row}} \in \mathcal{C}(A^T) \perp \mathbf{x}_{\text{null}} \in \mathcal{N}(A)$, so $\|\mathbf{x}\|_2^2 = \|\mathbf{x}_{\text{row}}\|_2^2 + \|\mathbf{x}_{\text{null}}\|_2^2$. Since $A^+ = V_r \Sigma_r^{-1} U_r^T$ outputs vectors strictly in $\text{span}(V_r) = \mathcal{C}(A^T)$, $\mathbf{x}_{\text{null}} = \mathbf{0}$, minimizing $\|\mathbf{x}\|_2$!

</details>

---

### Question 5
If $A$ is a symmetric matrix with eigenvalues $\{5, -3, 1\}$, what are the **singular values** of $A$?
- (A) $5, -3, 1$
- (B) $5, 3, 1$
- (C) $25, 9, 1$
- (D) $\sqrt{5}, \sqrt{3}, 1$

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
For a symmetric matrix $A = Q \Lambda Q^T$, $A^T A = A^2 = Q \Lambda^2 Q^T$ has eigenvalues $\lambda_i^2 \in \{25, 9, 1\}$. Taking non-negative square roots and sorting descending gives $\sigma_i = |\lambda_i| \in \{5, 3, 1\}$.

</details>

---

### Question 6
In $A = U \Sigma V^T$ with $\text{rank}(A) = r$, which columns of $V$ form an orthonormal basis for the **Null Space** $\mathcal{N}(A)$?
- (A) The first $r$ columns of $V$
- (B) The last $n - r$ columns of $V$
- (C) The first $r$ columns of $U$
- (D) The last $m - r$ columns of $U$

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
For $j > r$, $\sigma_j = 0$, so $A\mathbf{v}_j = \sigma_j \mathbf{u}_j = \mathbf{0}$. Since there are $n - r$ such orthonormal vectors and $\dim \mathcal{N}(A) = n - r$, $\{\mathbf{v}_{r+1}, \dots, \mathbf{v}_n\}$ is an orthonormal basis for $\mathcal{N}(A)$.

</details>
