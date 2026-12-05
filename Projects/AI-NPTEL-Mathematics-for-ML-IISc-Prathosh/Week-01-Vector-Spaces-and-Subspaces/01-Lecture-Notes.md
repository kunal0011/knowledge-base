# Week 01: Vector Spaces, Linear Independence, Rank, and the Four Fundamental Subspaces

> **Course:** Mathematics for Machine Learning (IISc Bengaluru — Prof. A. P. Prathosh NPTEL Style)  
> **Companion Lab:** [week01_subspaces_pytorch.py](week01_subspaces_pytorch.py)

---

## 1. Intuition & Motivation (101 Story)

Every Machine Learning dataset—whether 10,000 customer records with 50 features or 1,000 images of $28\times 28$ pixels—is stored as a **matrix** $A \in \mathbb{R}^{m \times n}$.
Suppose you collect housing data with three features: `area_sqft`, `area_sqm`, and `price`. Notice that `area_sqm` is **100% redundant** (`area_sqm = 0.0929 * area_sqft`). Even though your data sits in $\mathbb{R}^3$, all points actually lie on a flat **2D plane** (a subspace)!

Understanding linear algebra is not about memorizing determinant formulas—it is about seeing a matrix $A \in \mathbb{R}^{m \times n}$ as a **linear transformation** $T(\mathbf{x}) = A\mathbf{x}$ from $\mathbb{R}^n \to \mathbb{R}^m$, and decomposing both spaces into **four orthogonal subspaces** (Gilbert Strang's Fundamental Theorem of Linear Algebra). That decomposition immediately tells us:
- When a linear system $A\mathbf{x} = \mathbf{b}$ has **no solution**, **unique solution**, or **infinitely many solutions** (crucial for over/under-parameterized ML!).
- What information $A$ **preserves** (Row Space) vs. what information $A$ **destroys** (Null Space).

---

## 2. Key Idea & Geometric Interpretation

### 2.1 Linear Independence, Basis, and Dimension
- A set of vectors $\{\mathbf{v}_1, \dots, \mathbf{v}_k\}$ is **linearly independent** if the *only* way to form $\mathbf{0} = \sum_{i=1}^k c_i \mathbf{v}_i$ is $c_1 = \dots = c_k = 0$ (no vector is a redundant combination of the others).
- A **Basis** for a subspace $V$ is a linearly independent set that **spans** $V$: every vector in $V$ has a *unique* coordinate representation!
- **Dimension** $\dim(V)$ is the exact number of vectors in any basis of $V$.

### 2.2 The Four Fundamental Subspaces of $A \in \mathbb{R}^{m \times n}$ (Rank $r$)
1. **Column Space $\mathcal{C}(A) \subseteq \mathbb{R}^m$:** All possible outputs $A\mathbf{x}$ (linear combinations of columns). $\dim(\mathcal{C}(A)) = r$.
2. **Null Space $\mathcal{N}(A) \subseteq \mathbb{R}^n$:** All inputs $\mathbf{x}$ crushed to zero: $A\mathbf{x} = \mathbf{0}$. $\dim(\mathcal{N}(A)) = n - r$.
3. **Row Space $\mathcal{C}(A^T) \subseteq \mathbb{R}^n$:** Linear combinations of rows of $A$. $\dim(\mathcal{C}(A^T)) = r$.
4. **Left Null Space $\mathcal{N}(A^T) \subseteq \mathbb{R}^m$:** Solutions to $A^T\mathbf{y} = \mathbf{0}$. $\dim(\mathcal{N}(A^T)) = m - r$.

**Geometric Picture (Strang's Big Picture):**
- Inside $\mathbb{R}^n$ (input space), the **Row Space** ($\dim r$) and **Null Space** ($\dim n - r$) are **orthogonal complements**: $\mathcal{C}(A^T) \perp \mathcal{N}(A)$ and $\mathcal{C}(A^T) \oplus \mathcal{N}(A) = \mathbb{R}^n$! Every input $\mathbf{x}$ splits uniquely into $\mathbf{x} = \mathbf{x}_{\text{row}} + \mathbf{x}_{\text{null}}$, and $A$ kills $\mathbf{x}_{\text{null}}$ while mapping $\mathbf{x}_{\text{row}}$ bijectively onto $\mathcal{C}(A)$!
- Inside $\mathbb{R}^m$ (output space), $\mathcal{C}(A) \perp \mathcal{N}(A^T)$ and $\mathcal{C}(A) \oplus \mathcal{N}(A^T) = \mathbb{R}^m$.

---

## 3. Mathematical Formulation & Complete Derivations

### 3.1 Proof of Orthogonality: $\mathcal{C}(A^T) \perp \mathcal{N}(A)$
Let $\mathbf{x} \in \mathcal{N}(A)$, so $A\mathbf{x} = \mathbf{0}$. Writing $A$ by its rows $\mathbf{r}_1^T, \dots, \mathbf{r}_m^T$:

$$
A\mathbf{x} = \begin{bmatrix} \mathbf{r}_1^T \mathbf{x} \\ \vdots \\ \mathbf{r}_m^T \mathbf{x} \end{bmatrix} = \begin{bmatrix} 0 \\ \vdots \\ 0 \end{bmatrix} \implies \mathbf{r}_i^T \mathbf{x} = 0 \quad \forall i
$$

Now any vector $\mathbf{v} \in \mathcal{C}(A^T)$ is a linear combination of rows: $\mathbf{v} = A^T \mathbf{y} = \sum_{i=1}^m y_i \mathbf{r}_i$. Taking the inner product:

$$
\mathbf{v}^T \mathbf{x} = (A^T \mathbf{y})^T \mathbf{x} = \mathbf{y}^T (A\mathbf{x}) = \mathbf{y}^T \mathbf{0} = 0
$$

Hence every vector in $\mathcal{C}(A^T)$ is orthogonal to every vector in $\mathcal{N}(A)$! Replacing $A$ with $A^T$ simultaneously proves $\mathcal{C}(A) \perp \mathcal{N}(A^T)$.

### 3.2 Rank-Nullity Theorem
For any matrix $A \in \mathbb{R}^{m \times n}$:

$$
\text{rank}(A) + \text{nullity}(A) = n \qquad \big(\dim \mathcal{C}(A) + \dim \mathcal{N}(A) = n\big)
$$

**Why?** Gaussian elimination to Row Echelon Form (REF) produces $r$ pivot columns (giving $r$ linearly independent columns $\implies \text{rank}(A) = r$) and $n - r$ free columns (each free variable gives one independent special solution to $A\mathbf{x} = \mathbf{0}$, so $\dim \mathcal{N}(A) = n - r$).

### 3.3 Existence and Uniqueness of $A\mathbf{x} = \mathbf{b}$
- **Existence:** $A\mathbf{x} = \mathbf{b}$ has at least one solution iff $\mathbf{b} \in \mathcal{C}(A)$ (equivalently, $\text{rank}([A \mid \mathbf{b}]) = \text{rank}(A)$).
- **Uniqueness (when solution exists):** If $\mathbf{x}_p$ is one particular solution ($A\mathbf{x}_p = \mathbf{b}$), then *every* solution has the form $\mathbf{x} = \mathbf{x}_p + \mathbf{x}_n$ where $\mathbf{x}_n \in \mathcal{N}(A)$. Thus the solution is unique iff $\mathcal{N}(A) = \{\mathbf{0}\}$ ($\text{rank}(A) = n$, full column rank).

---

## 4. Research Context & Landmark References

| Reference | Authors / Context | Relevance to ML |
| :--- | :--- | :--- |
| **Linear Algebra and Its Applications** | Gilbert Strang (1976–2023) | Formalized the Four Fundamental Subspaces & orthogonality diagram. |
| **Overparameterized Linear Models** | Bartlett et al. (2020) | When $n > m$ (wide models), $\mathcal{N}(A)$ is nontrivial; SGD converges to minimum-norm solution $\mathbf{x} \in \mathcal{C}(A^T)$. |

---

## 5. Worked Numericals

### Numerical 1: Finding Rank and Four Subspace Dimensions
Consider $A = \begin{bmatrix} 1 & 2 & 3 & 1 \\ 2 & 4 & 6 & 2 \\ 1 & 2 & 4 & 2 \end{bmatrix} \in \mathbb{R}^{3 \times 4}$. Find $\text{rank}(A)$, $\dim \mathcal{N}(A)$, $\dim \mathcal{N}(A^T)$, and a basis for $\mathcal{N}(A)$.

**Solution:**
1. Row reduction ($R_2 \leftarrow R_2 - 2R_1$, $R_3 \leftarrow R_3 - R_1$):

$$
\begin{bmatrix} 1 & 2 & 3 & 1 \\ 0 & 0 & 0 & 0 \\ 0 & 0 & 1 & 1 \end{bmatrix} \xrightarrow{\text{swap } R_2, R_3} \begin{bmatrix} \mathbf{1} & 2 & 3 & 1 \\ 0 & 0 & \mathbf{1} & 1 \\ 0 & 0 & 0 & 0 \end{bmatrix}
$$

2. Pivots are in columns $1$ and $3$, so $r = \text{rank}(A) = 2$.
   - $\dim \mathcal{C}(A) = \dim \mathcal{C}(A^T) = 2$.
   - $\dim \mathcal{N}(A) = n - r = 4 - 2 = 2$.
   - $\dim \mathcal{N}(A^T) = m - r = 3 - 2 = 1$.
3. Free variables are $x_2, x_4$. From row 2: $x_3 + x_4 = 0 \implies x_3 = -x_4$. From row 1: $x_1 + 2x_2 + 3x_3 + x_4 = 0 \implies x_1 = -2x_2 + 2x_4$.
   - Set $(x_2, x_4) = (1, 0) \implies \mathbf{v}_1 = [-2, 1, 0, 0]^T$.
   - Set $(x_2, x_4) = (0, 1) \implies \mathbf{v}_2 = [2, 0, -1, 1]^T$.
   Basis for $\mathcal{N}(A)$: $\{\mathbf{v}_1, \mathbf{v}_2\}$.

### Numerical 2: Rank of an Outer Product
Let $\mathbf{u} = [1, 2, -1]^T$ and $\mathbf{v} = [3, 0, 4, 1]^T$. What is the rank of $A = \mathbf{u}\mathbf{v}^T \in \mathbb{R}^{3 \times 4}$?

**Solution:**
Every column of $\mathbf{u}\mathbf{v}^T$ is a scalar multiple $v_j \mathbf{u}$ of the single non-zero vector $\mathbf{u}$. Therefore $\mathcal{C}(A) = \text{span}\{\mathbf{u}\}$, so $\text{rank}(A) = 1$!

---

### Numerical 3: Verifying Orthogonality $\mathcal{C}(A^T) \perp \mathcal{N}(A)$

For $A = \begin{bmatrix} 1 & 2 & -1 \\ 2 & 4 & -2 \end{bmatrix}$, find a basis for Row Space $\mathcal{C}(A^T)$ and Null Space $\mathcal{N}(A)$, and verify every basis pair is orthogonal.

**Solution:**
- Row 2 $= 2 \times$ Row 1, so $\text{rank}(A) = 1$ and Row Space basis is $\mathbf{r}_1 = [1, 2, -1]^T$.
- Null space $x_1 + 2x_2 - x_3 = 0 \implies \mathbf{v}_1 = [-2, 1, 0]^T, \mathbf{v}_2 = [1, 0, 1]^T$.
- Dot products: $\mathbf{r}_1^T \mathbf{v}_1 = -2 + 2 + 0 = \mathbf{0}$, $\mathbf{r}_1^T \mathbf{v}_2 = 1 + 0 - 1 = \mathbf{0}$.

### Numerical 4: Existence & General Solution of $A\mathbf{x} = \mathbf{b}$

Using $A = \begin{bmatrix} 1 & 2 & -1 \\ 2 & 4 & -2 \end{bmatrix}$ and $\mathbf{b} = [3, 6]^T$, write the complete solution set $\mathbf{x} = \mathbf{x}_p + \mathbf{x}_n$.

**Solution:**
Particular solution (set free vars $x_2 = x_3 = 0$): $\mathbf{x}_p = [3, 0, 0]^T$.
General solution:

$$
\mathbf{x} = \begin{bmatrix} 3 \\ 0 \\ 0 \end{bmatrix} + c_1 \begin{bmatrix} -2 \\ 1 \\ 0 \end{bmatrix} + c_2 \begin{bmatrix} 1 \\ 0 \\ 1 \end{bmatrix}, \qquad c_1, c_2 \in \mathbb{R}
$$

---

## 6. Common Pitfalls & Summary Checklist

- **Pitfall 1 — Confusing Row Space vs. Column Space after Row Reduction:** Row operations *preserve* the Row Space $\mathcal{C}(A^T)$ and Null Space $\mathcal{N}(A)$, but they **change** the Column Space $\mathcal{C}(A)$! To form a basis for $\mathcal{C}(A)$, pick the pivot columns from the **original** matrix $A$, not the echelon form.
- **Pitfall 2 — $\text{rank}(AB) \le \min(\text{rank}(A), \text{rank}(B))$:** Matrix multiplication can never *increase* rank.

**Checklist:**
- [ ] Prove $\mathcal{C}(A^T) \perp \mathcal{N}(A)$ and state the dimensions of all 4 subspaces.
- [ ] Solve $A\mathbf{x} = \mathbf{0}$ by identifying pivot and free variables.
- [ ] Run [week01_subspaces_pytorch.py](week01_subspaces_pytorch.py) to verify the 4 subspaces and orthogonality numerically.
