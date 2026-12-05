# Chapters 13–14: Solved Numericals

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch13_14_unsupervised.py](ch13_14_unsupervised.py)

---

### Type 1: 1-Step $k$-Means Lloyd Update
**Problem:** Points $\{0, 2, 8, 10\}$ with initial centroids $m_1 = 1, m_2 = 3$. Run 1 Lloyd iteration.

**Solution:**
- **Assign:** $0 \to m_1 (1)$, $2 \to m_1 \text{ or } m_2$ (tie $\to m_1$), $8 \to m_2$, $10 \to m_2$. Clusters: $C_1 = \{0, 2\}$, $C_2 = \{8, 10\}$.
- **Update centroids:** $m_1 = \frac{0+2}{2} = 1$, $m_2 = \frac{8+10}{2} = 9$.
- Next assign: $\{0, 2\}$ still closer to $1$; $\{8, 10\}$ closer to $9$ $\implies$ **converged** with WCSS $= 2(1^2) + 2(1^2) = 4$!

---

### Type 2: Graph Laplacian Connected Components
**Problem:** A 4-node graph has edges $(1, 2)$ and $(3, 4)$ (2 disconnected components). Write $L = D - W$ and find its multiplicity of eigenvalue $0$.

**Solution:**
$L = \begin{bmatrix} 1 & -1 & 0 & 0 \\ -1 & 1 & 0 & 0 \\ 0 & 0 & 1 & -1 \\ 0 & 0 & -1 & 1 \end{bmatrix}$ has eigenvalues $\{0, 0, 2, 2\}$.
Multiplicity of $\lambda = 0$ is **$2$** (equals the exact number of connected components!), spanned by $[1, 1, 0, 0]^\top$ and $[0, 0, 1, 1]^\top$.
