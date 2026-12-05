# Chapter 2: d-Separation, Markov Equivalence & Causal Discovery (Deep Dive)

## 1. Beginner Intuition
A DAG is a compact blueprint of **every** conditional independence in a distribution. **d-Separation** lets us read off whether $X \perp\!\!\!\perp Y \mid \mathbf{Z}$ by tracing paths on the graph — just like checking whether water can flow through pipes where valves (nodes) are open or closed!

## 2. Core Mathematics

### 2.1 Formal Definition of d-Separation
Let $p$ be an undirected path between $X$ and $Y$ in a DAG $G$, and let $\mathbf{Z}$ be a set of nodes not containing $X$ or $Y$. Path $p$ is **d-separated (blocked)** by $\mathbf{Z}$ if and only if $p$ contains at least one triple $(A, B, C)$ such that:
1. $A \to B \to C$ (chain) or $A \leftarrow B \to C$ (fork), and **$B \in \mathbf{Z}$**, **OR**
2. $A \to B \leftarrow C$ (collider), and **$B \notin \mathbf{Z}$ AND $\text{De}(B) \cap \mathbf{Z} = \emptyset$** (neither $B$ nor any descendant of $B$ is conditioned on).

Two sets $\mathbf{X}, \mathbf{Y}$ are **d-separated** by $\mathbf{Z}$ in $G$, written $(\mathbf{X} \perp\!\!\!\perp \mathbf{Y} \mid \mathbf{Z})_G$, if **every** path between any $x \in \mathbf{X}$ and $y \in \mathbf{Y}$ is blocked by $\mathbf{Z}$.
- **Soundness:** $(\mathbf{X} \perp\!\!\!\perp \mathbf{Y} \mid \mathbf{Z})_G \implies \mathbf{X} \perp\!\!\!\perp \mathbf{Y} \mid \mathbf{Z}$ in *every* SCM compatible with $G$.
- **Completeness (Faithfulness):** Assuming no accidental exact cancellations of path coefficients (**faithfulness**), the converse also holds!

### 2.2 Proof Sketch: Why Conditioning on a Collider Opens It
Consider $A \to B \leftarrow C$ with $A, C \sim \text{Bernoulli}(0.5)$ independent, and $B = A \oplus C$ (XOR) or $B = \mathbb{I}(A + C \ge 1)$:
$$P(A, C \mid B = b) = \frac{P(B = b \mid A, C) P(A) P(C)}{P(B = b)}.$$
Even though $P(A, C) = P(A)P(C)$ factors, the likelihood term $P(B = b \mid A, C)$ couples $A$ and $C$ inside the same function! Therefore $P(A, C \mid B = b) \ne P(A \mid B = b) P(C \mid B = b)$.

### 2.3 Markov Equivalence & The PC Discovery Algorithm
Two DAGs are **Markov equivalent** if they encode the exact same d-separations.
- **Verma-Pearl Theorem:** Two DAGs are Markov equivalent **iff** they have the **same skeleton** (undirected edges) and the **same v-structures** (unshielded colliders $A \to B \leftarrow C$ where $A$ and $C$ are not directly connected)!
- **PC Algorithm (Causal Discovery):**
  1. Start with a complete undirected graph.
  2. Delete edge $X - Y$ if $X \perp\!\!\!\perp Y \mid \mathbf{S}$ for some subset $\mathbf{S}$.
  3. For every unshielded triple $X - Z - Y$ (no edge $X - Y$), orient $X \to Z \leftarrow Y$ **iff** $Z \notin \mathbf{S}_{XY}$ (because $Z$ acted as a collider, not a chain/fork!).
  4. Propagate remaining orientations (Meek's rules) without creating cycles or new v-structures.

---

## 3. Step-by-Step "Trivial" Details Explained
1. **What is M-Bias and why shouldn't you "just control for all pre-treatment variables"?**
   In the M-graph $X \leftarrow U_1 \to Z \leftarrow U_2 \to Y$ (with no $X \to Y$ edge), $Z$ is a **pre-treatment** variable! Marginally, the path $X \leftarrow U_1 \to Z \leftarrow U_2 \to Y$ is **blocked** at the collider $Z$, so $X \perp\!\!\!\perp Y$ (unbiased zero effect). If you naively condition on $Z$, you **open** the collider and create spurious bias between $X$ and $Y$!
2. **Why is an unshielded collider $A \to B \leftarrow C$ uniquely identifiable from observational data, whereas $A \to B \to C$ is not?**
   In $A \to B \leftarrow C$ (with no $A-C$ edge), $A \perp\!\!\!\perp C$ marginally, and $A \not\!\perp\!\!\!\perp C \mid B$. In all three non-collider orientations ($A \to B \to C$, $A \leftarrow B \leftarrow C$, $A \leftarrow B \to C$), $A \not\!\perp\!\!\!\perp C$ marginally, and $A \perp\!\!\!\perp C \mid B$. The collider flips the independence pattern!
3. **What is Faithfulness and when can it fail?**
   Faithfulness fails when two causal paths **cancel out exactly** — e.g., $X \to Y$ has direct effect $+2$, while $X \to Z \to Y$ has indirect effect $1 \times (-2) = -2$, making $\text{Cov}(X, Y) = 0$ even though $X$ and $Y$ are d-connected!
