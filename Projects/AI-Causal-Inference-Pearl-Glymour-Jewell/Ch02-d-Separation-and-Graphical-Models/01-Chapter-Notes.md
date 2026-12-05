# Chapter 2: d-Separation, Markov Equivalence & Causal Discovery

| Field | Details |
|---|---|
| **Module** | [Causal Inference — Pearl, Glymour & Jewell](../README.md) |
| **Book Chapters** | Chapter 2: Graphical Models and Their Applications |
| **Prerequisites** | [Chapter 1 — Probability, Graphs & Simpson's Paradox](../Ch01-Probability-Graphs-and-Simpsons-Paradox/01-Chapter-Notes.md) |
| **Companion Lab** | [ch02_d_separation.py](ch02_d_separation.py) |
| **Solved Numericals** | [02-Solved-Numericals.md](02-Solved-Numericals.md) |
| **Key Concepts** | d-Separation, Collider Bias, Berkson's Paradox, M-Bias, Markov Equivalence, Verma–Pearl Theorem, PC Algorithm |

---

## 1. Chapter Overview & Visual Architecture

Having established the three elemental 3-node junctions in [Chapter 1](../Ch01-Probability-Graphs-and-Simpsons-Paradox/01-Chapter-Notes.md), we now scale up to arbitrary DAGs. **d-Separation** provides a purely graphical criterion to read off every conditional independence implied by a DAG, while **Markov equivalence** and the **PC algorithm** determine how much of that DAG can be recovered from observational data alone — laying the groundwork for causal identification in [Chapter 3](../Ch03-Interventions-Backdoor-and-Frontdoor/01-Chapter-Notes.md).

```mermaid
flowchart LR
    D["Causal DAG G"] -->|"d-Separation Rules"| CI["Conditional Independencies<br/>(X indep Y given Z)"]
    CI -->|"PC Algorithm + Faithfulness"| CPDAG["CPDAG / Markov Equivalence Class<br/>(Skeleton + V-Structures)"]
    CPDAG -->|"Additional Knowledge / Experiments"| D
```

---

## 2. Beginner Intuition ("Why This Exists")

A DAG is a compact blueprint of **every** conditional independence in a distribution. **d-Separation** ("directional separation") lets us read off whether $X \perp\!\!\!\perp Y \mid \mathbf{Z}$ by tracing paths on the graph — just like checking whether water can flow through pipes where valves (nodes) are open or closed.

Without d-separation, practitioners often follow the dangerous heuristic *"control for all pre-treatment variables."* In reality, conditioning on the wrong pre-treatment variable (such as an **M-bias collider**) can *create* spurious correlation where none existed!

---

## 3. Core Mathematics & Derivations

### 3.1 Formal Definition of d-Separation

Let $p$ be an undirected path between $X$ and $Y$ in a DAG $G$, and let $\mathbf{Z}$ be a set of nodes not containing $X$ or $Y$. Path $p$ is **d-separated (blocked)** by $\mathbf{Z}$ if and only if $p$ contains at least one triple $(A, B, C)$ such that:

1. $A \to B \to C$ (chain) or $A \leftarrow B \to C$ (fork), and **$B \in \mathbf{Z}$**, **OR**
2. $A \to B \leftarrow C$ (collider), and **$B \notin \mathbf{Z}$ AND $\text{De}(B) \cap \mathbf{Z} = \emptyset$** (neither $B$ nor any descendant of $B$ is conditioned on).

Two disjoint sets $\mathbf{X}, \mathbf{Y}$ are **d-separated** by $\mathbf{Z}$ in $G$, written $(\mathbf{X} \perp\!\!\!\perp \mathbf{Y} \mid \mathbf{Z})_G$, if **every** path between any $x \in \mathbf{X}$ and $y \in \mathbf{Y}$ is blocked by $\mathbf{Z}$.

- **Soundness:** $(\mathbf{X} \perp\!\!\!\perp \mathbf{Y} \mid \mathbf{Z})_G \implies \mathbf{X} \perp\!\!\!\perp \mathbf{Y} \mid \mathbf{Z}$ in *every* SCM compatible with $G$.
- **Completeness (Faithfulness):** Assuming no accidental exact cancellations of path coefficients (**faithfulness**), the converse also holds.

### 3.2 Proof Sketch: Why Conditioning on a Collider Opens It

Consider $A \to B \leftarrow C$ with $A, C \sim \text{Bernoulli}(0.5)$ independent, and $B = A \oplus C$ (XOR) or $B = \mathbb{I}(A + C \ge 1)$ (OR gate / Berkson's Paradox):

$$
P(A, C \mid B = b) = \frac{P(B = b \mid A, C) P(A) P(C)}{P(B = b)}.
$$

Even though $P(A, C) = P(A)P(C)$ factors marginally, the likelihood term $P(B = b \mid A, C)$ couples $A$ and $C$ inside the same function. Therefore, $P(A, C \mid B = b) \ne P(A \mid B = b) P(C \mid B = b)$.

For the OR-gate $B = \mathbb{I}(A + C \ge 1)$ with $P(A=1) = P(C=1) = 0.5$, conditioning on $B = 1$ yields $P(A=1, C=1 \mid B=1) = 1/3$, whereas $P(A=1 \mid B=1) = 2/3$ and $P(C=1 \mid B=1) = 2/3$. Thus:

$$
\text{Cov}(A, C \mid B = 1) = \frac{1}{3} - \left(\frac{2}{3}\right)\left(\frac{2}{3}\right) = -\frac{1}{9} \ne 0.
$$

### 3.3 Markov Equivalence & The PC Discovery Algorithm

Two DAGs are **Markov equivalent** if they encode the exact same set of d-separations.

- **Verma–Pearl Theorem:** Two DAGs are Markov equivalent **if and only if** they have the **same skeleton** (undirected edges) and the **same v-structures** (unshielded colliders $A \to B \leftarrow C$ where $A$ and $C$ are not directly connected).
- In a **linear Gaussian SCM** with $n$ nodes and sample matrix $\mathbf{D} \in \mathbb{R}^{N \times n}$, conditional independence $X_i \perp\!\!\!\perp X_j \mid \mathbf{X}_S$ reduces to zero partial correlation $\rho_{ij \cdot S} = 0$, computed from the precision submatrix $\mathbf{\Omega}_{ij,S} = \mathbf{\Sigma}_{\{i,j\}\cup S}^{-1} \in \mathbb{R}^{(|S|+2)\times(|S|+2)}$.

### 3.4 Step-by-Step "Trivial" Details Explained

1. **What is M-Bias and why shouldn't you "just control for all pre-treatment variables"?**
   In the M-graph $X \leftarrow U_1 \to Z \leftarrow U_2 \to Y$ (with no $X \to Y$ edge), $Z$ is a **pre-treatment** variable. Marginally, the path $X \leftarrow U_1 \to Z \leftarrow U_2 \to Y$ is **blocked** at the collider $Z$, so $X \perp\!\!\!\perp Y$ (unbiased zero effect). If you naively condition on $Z$, you **open** the collider and create spurious bias between $X$ and $Y$.
2. **Why is an unshielded collider $A \to B \leftarrow C$ uniquely identifiable from observational data, whereas $A \to B \to C$ is not?**
   In $A \to B \leftarrow C$ (with no $A - C$ edge), $A \perp\!\!\!\perp C$ marginally, and $A \not\!\perp\!\!\!\perp C \mid B$. In all three non-collider orientations ($A \to B \to C$, $A \leftarrow B \leftarrow C$, $A \leftarrow B \to C$), $A \not\!\perp\!\!\!\perp C$ marginally, and $A \perp\!\!\!\perp C \mid B$. The collider flips the independence pattern.
3. **What is Faithfulness and when can it fail?**
   Faithfulness fails when two causal paths **cancel out exactly** — e.g., $X \to Y$ has direct effect $+2$, while $X \to Z \to Y$ has indirect effect $1 \times (-2) = -2$, making $\text{Cov}(X, Y) = 0$ even though $X$ and $Y$ are d-connected.

---

## 4. Algorithms, Failure Modes & Edge Cases

### 4.1 The PC Algorithm (Constraint-Based Causal Discovery)

1. Start with a complete undirected graph $G$ over all variables $\mathbf{V}$.
2. For conditioning set sizes $\ell = 0, 1, 2, \dots$: delete edge $X - Y$ if $X \perp\!\!\!\perp Y \mid \mathbf{S}$ for some adjacent subset $\mathbf{S}$ of size $\ell$, and record $\mathbf{S}_{XY} = \mathbf{S}$.
3. For every unshielded triple $X - Z - Y$ (no edge $X - Y$), orient $X \to Z \leftarrow Y$ **iff** $Z \notin \mathbf{S}_{XY}$ (because $Z$ acted as a collider, not a chain/fork).
4. Propagate remaining orientations (**Meek's rules**) without creating directed cycles or new v-structures, returning a Completed Partially Directed Acyclic Graph (CPDAG).

### 4.2 Failure Modes & Edge Cases

- **Faithfulness Violations:** Exact path cancellations fool the PC algorithm into deleting true edges.
- **Finite-Sample Test Errors:** A single false-positive independence test early in PC can cascade into wrong edge deletions and flipped v-structures later.
- **Latent Confounders:** Standard PC assumes causal sufficiency (no unobserved common causes); with latent variables, FCI (Fast Causal Inference) must be used instead.
- **Selection Bias (Berkson's Paradox):** Conditioning on a common effect (e.g., studying only hospitalized patients or admitted students) induces negative correlation between independent causes.

---

## 5. Lab & Companion Walkthrough

- **Python Lab ([ch02_d_separation.py](ch02_d_separation.py)):** Simulates $N = 200{,}000$ samples to verify Berkson's Paradox ($\text{Cov}(T, A) \approx 0$ marginally vs. $\text{Cov}(T, A \mid S=1) \approx -1/9$) and demonstrates M-bias where conditioning on a pre-treatment collider $Z_2$ induces spurious correlation between $X$ and $Y$.
- **Solved Numericals ([02-Solved-Numericals.md](02-Solved-Numericals.md)):** Practices d-separation path tracing on a 5-node DAG (Numerical 1) and derives the exact $-1/9$ conditional covariance in Berkson's Paradox (Numerical 2).

---

## 6. Summary, Key Takeaways & Navigation

- **d-Separation:** A path is blocked if it contains a conditioned chain/fork or an unconditioned collider (with no conditioned descendants).
- **Collider Bias:** Conditioning on a common effect (or its descendant) opens a blocked path and creates spurious dependence (Berkson's Paradox, M-bias).
- **Verma–Pearl Theorem:** Observational data identifies a DAG only up to its skeleton and unshielded v-structures (its Markov equivalence class).
- **PC Algorithm:** Recovers the CPDAG via iterative conditional independence testing, v-structure orientation, and Meek's rules — assuming faithfulness and causal sufficiency.

← [Previous: Ch 1 — Probability, Graphs & Simpson's Paradox](../Ch01-Probability-Graphs-and-Simpsons-Paradox/01-Chapter-Notes.md) | [Module Index](../README.md) | [Next: Ch 3 — Interventions, Backdoor & Frontdoor](../Ch03-Interventions-Backdoor-and-Frontdoor/01-Chapter-Notes.md) →
