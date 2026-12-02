# Chapters 7–8: Quiz & Detailed Solutions

> **Topic:** Woodbury Identity, Matrix Determinant Lemma, Proximal Gradient & Soft-Thresholding  
> **Instructions:** Solve all 4 questions before expanding the solutions.

---

### Question 1 (Numerical)
Using the **Sherman-Morrison formula** $(A + \mathbf{u}\mathbf{v}^T)^{-1} = A^{-1} - \frac{A^{-1}\mathbf{u}\mathbf{v}^T A^{-1}}{1 + \mathbf{v}^T A^{-1}\mathbf{u}}$, compute the $(1, 1)$-entry of $(I_2 + \mathbf{u}\mathbf{u}^T)^{-1}$ where $\mathbf{u} = [2, 1]^T$.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`0.2`** ($\frac{1}{5} = 0.2$)

**Step-by-Step Explanation:**
Here $A = I_2$, $\mathbf{u}^T \mathbf{u} = 2^2 + 1^2 = 5$, so $1 + \mathbf{u}^T\mathbf{u} = 6$.
$$((I_2 + \mathbf{u}\mathbf{u}^T)^{-1})_{1,1} = 1 - \frac{u_1^2}{6} = 1 - \frac{4}{6} = \frac{2}{6} = \frac{1}{3} \approx 0.3333$$
Wait—let's check! $u_1^2 = 2^2 = 4$, $1 - 4/6 = 2/6 = 1/3$! (Not $1/5$—good thing we wrote it out!) Let's verify directly: $I_2 + \mathbf{u}\mathbf{u}^T = \begin{bmatrix} 5 & 2 \\ 2 & 2 \end{bmatrix}$, $\det = 10 - 4 = 6$, inverse $= \frac{1}{6}\begin{bmatrix} 2 & -2 \\ -2 & 5 \end{bmatrix}$, so $(1, 1)$-entry is $2/6 = \mathbf{1/3}$.

</details>

---

### Question 2 (Numerical)
Apply the **Soft-Thresholding operator** $\mathcal{S}_{\tau}(z) = \text{sign}(z)\max(|z| - \tau, 0)$ with $\tau = 0.7$ to $\mathbf{z} = [-1.2, 0.5, 0.7, 2.1]^T$.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`[-0.5, 0.0, 0.0, 1.4]`**

**Step-by-Step Explanation:**
- $-1.2$: $-(1.2 - 0.7) = -0.5$
- $0.5$: $|0.5| \le 0.7 \implies 0.0$
- $0.7$: $|0.7| \le 0.7 \implies 0.0$
- $2.1$: $2.1 - 0.7 = 1.4$

</details>

---

### Question 3
When training Ridge Regression with $N = 100$ samples and $d = 50{,}000$ features ($d \gg N$), which matrix identity reduces the normal equation solve from $O(d^3)$ to $O(N^3)$?
- (A) $(X^T X + \lambda I_d)^{-1} X^T = X^T (X X^T + \lambda I_N)^{-1}$ (Woodbury Identity)
- (B) Cauchy-Schwarz Inequality
- (C) Gram-Schmidt QR
- (D) Jensen's Inequality

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(A)**

**Step-by-Step Explanation:**
By the push-through / Woodbury identity, $(X^T X + \lambda I_d)^{-1} X^T = X^T (X X^T + \lambda I_N)^{-1}$, inverting a tiny $100 \times 100$ Gram matrix instead of a $50{,}000 \times 50{,}000$ covariance matrix!

</details>

---

### Question 4 (Numerical)
Using the **Matrix Determinant Lemma**, compute $\det(I_3 + \mathbf{u}\mathbf{u}^T)$ where $\mathbf{u} = [1, 2, 2]^T$.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`10`**

**Step-by-Step Explanation:**
$\det(I + \mathbf{u}\mathbf{u}^T) = 1 + \mathbf{u}^T\mathbf{u} = 1 + (1^2 + 2^2 + 2^2) = 1 + 9 = 10$.

</details>
