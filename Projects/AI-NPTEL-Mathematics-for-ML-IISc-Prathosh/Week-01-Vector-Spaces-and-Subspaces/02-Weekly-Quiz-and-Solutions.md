# Week 01: Weekly Quiz & Detailed Solutions

> **Topic:** Vector Spaces, Linear Independence, Rank-Nullity & Four Fundamental Subspaces  
> **Instructions:** Solve all 6 questions before expanding the solutions.

---

### Question 1
Let $A \in \mathbb{R}^{5 \times 8}$ have $\text{rank}(A) = 3$. What are the dimensions of the Null Space $\mathcal{N}(A)$ and the Left Null Space $\mathcal{N}(A^T)$?
- (A) $\dim \mathcal{N}(A) = 2$, $\dim \mathcal{N}(A^T) = 5$
- (B) $\dim \mathcal{N}(A) = 5$, $\dim \mathcal{N}(A^T) = 2$
- (C) $\dim \mathcal{N}(A) = 3$, $\dim \mathcal{N}(A^T) = 3$
- (D) $\dim \mathcal{N}(A) = 5$, $\dim \mathcal{N}(A^T) = 5$

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Here $m = 5, n = 8, r = 3$:
- $\dim \mathcal{N}(A) = n - r = 8 - 3 = 5$.
- $\dim \mathcal{N}(A^T) = m - r = 5 - 3 = 2$.

</details>

---

### Question 2
Which pair of subspaces of $A \in \mathbb{R}^{m \times n}$ are **orthogonal complements** inside $\mathbb{R}^n$?
- (A) Column Space $\mathcal{C}(A)$ and Null Space $\mathcal{N}(A)$
- (B) Row Space $\mathcal{C}(A^T)$ and Null Space $\mathcal{N}(A)$
- (C) Row Space $\mathcal{C}(A^T)$ and Left Null Space $\mathcal{N}(A^T)$
- (D) Column Space $\mathcal{C}(A)$ and Row Space $\mathcal{C}(A^T)$

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Both $\mathcal{C}(A^T)$ and $\mathcal{N}(A)$ live in $\mathbb{R}^n$. For any $\mathbf{x} \in \mathcal{N}(A)$ and $\mathbf{v} = A^T\mathbf{y} \in \mathcal{C}(A^T)$, $\mathbf{v}^T\mathbf{x} = \mathbf{y}^T(A\mathbf{x}) = 0$, and their dimensions sum to $r + (n - r) = n$. Thus $\mathcal{C}(A^T) \perp \mathcal{N}(A)$ and $\mathcal{C}(A^T) \oplus \mathcal{N}(A) = \mathbb{R}^n$.

</details>

---

### Question 3 (Numerical)
Consider the matrix $A = \begin{bmatrix} 1 & 3 & 2 \\ 2 & 6 & 4 \\ -1 & -3 & -2 \end{bmatrix}$. What is $\text{rank}(A)$?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`1`**

**Step-by-Step Explanation:**
Row 2 is $2 \times$ Row 1, and Row 3 is $-1 \times$ Row 1. Equivalently, $A = [1, 2, -1]^T [1, 3, 2]$ is an outer product of two non-zero vectors, so $\text{rank}(A) = 1$.

</details>

---

### Question 4 (Numerical)
Suppose $A \in \mathbb{R}^{4 \times 6}$ and $B \in \mathbb{R}^{6 \times 3}$, with $\text{rank}(A) = 4$ and $\text{rank}(B) = 2$. What is the **maximum possible** value of $\text{rank}(AB)$?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`2`**

**Step-by-Step Explanation:**
For any compatible matrices $A, B$, $\text{rank}(AB) \le \min(\text{rank}(A), \text{rank}(B)) = \min(4, 2) = 2$. Matrix multiplication cannot create new independent directions beyond what $B$ outputs.

</details>

---

### Question 5
Suppose $A \in \mathbb{R}^{100 \times 20}$ has full column rank ($r = 20$). Which statement about $A\mathbf{x} = \mathbf{b}$ is ALWAYS true?
- (A) A solution exists for every $\mathbf{b} \in \mathbb{R}^{100}$.
- (B) If a solution exists, it is **unique** because $\mathcal{N}(A) = \{\mathbf{0}\}$.
- (C) There are infinitely many solutions for every $\mathbf{b}$.
- (D) $\dim \mathcal{N}(A) = 80$.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Since $r = n = 20$, $\dim \mathcal{N}(A) = 20 - 20 = 0 \implies \mathcal{N}(A) = \{\mathbf{0}\}$. Whenever $\mathbf{b} \in \mathcal{C}(A)$, the solution is unique. However, because $\dim \mathcal{C}(A) = 20 < 100$, most $\mathbf{b} \in \mathbb{R}^{100}$ do *not* lie in $\mathcal{C}(A)$ (an overdetermined system, motivating Least Squares in Week 02!).

</details>

---

### Question 6
To find a basis for the **Column Space** $\mathcal{C}(A)$ using Gaussian elimination (Reduced Row Echelon Form $R = \text{rref}(A)$), which columns should you choose?
- (A) The pivot columns of $R$
- (B) The pivot columns of the **original** matrix $A$ corresponding to the pivot positions in $R$
- (C) The non-pivot (free) columns of $A$
- (D) The non-zero rows of $R$

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Elementary row operations preserve linear dependencies among columns, so the pivot column indices in $R$ identify a maximal linearly independent subset of columns in $A$. However, row operations *alter* the column vectors themselves (e.g., turning $[1, 2, 1]^T$ into $[1, 0, 0]^T$), so you must take the corresponding columns from the **original** $A$.

</details>
