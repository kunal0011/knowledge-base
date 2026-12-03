# Chapters 22–23: Recommender Systems and Probabilistic Graphical Models (DAGs & MRFs)

> **Book:** Kevin P. Murphy, *Probabilistic Machine Learning: An Introduction* (Vol. 1, MIT Press, 2022), Part V (Ch. 22–23)  
> **Companion Lab:** [ch22_23_pgm_pytorch.py](ch22_23_pgm_pytorch.py)

---

## 1. Intuition & Engineering Motivation (Chapters 22–23)

1. **Recommender Systems (Ch. 22):** Real user-item interaction matrices $R \in \mathbb{R}^{U \times M}$ are $99\%+$ missing! **Matrix Factorization** discovers $K \ll \min(U, M)$ latent taste/genre dimensions so every user and item is represented by a compact embedding $\mathbf{u}_u, \mathbf{v}_i \in \mathbb{R}^K$.
2. **Probabilistic Graphical Models (Ch. 23):** A joint distribution over $D = 100$ binary variables requires $2^{100} - 1 \approx 10^{30}$ parameters without structure! Graphs encode **conditional independence** to factorize $p(\mathbf{x})$ into tiny local tables—either **Directed (Bayesian Networks / DAGs)** or **Undirected (Markov Random Fields / MRFs)**.

---

## 2. Recommender Systems & Matrix Factorization (Chapter 22)

### 2.1 Explicit Ratings & Alternating Least Squares (ALS)
Predict rating $\hat{R}_{ui} = \mu + b_u + b_i + \mathbf{u}_u^T \mathbf{v}_i$ by minimizing regularized squared error over observed pairs $(u, i) \in \Omega$:

$$
\mathcal{L}(U, V) = \sum_{(u, i) \in \Omega} \big(R_{ui} - \mathbf{u}_u^T \mathbf{v}_i\big)^2 + \lambda\left(\sum_{u=1}^U \|\mathbf{u}_u\|_2^2 + \sum_{i=1}^M \|\mathbf{v}_i\|_2^2\right)
$$

Notice that $\mathcal{L}(U, V)$ is **bi-convex** (not jointly convex in $(U, V)$, but **strictly convex** in $U$ when $V$ is fixed, and vice versa!).
**ALS Closed-Form Update:** Holding $V$ fixed, the objective splits independently for each user $u$:

$$
\mathbf{u}_u^* = \left(\sum_{i : (u, i) \in \Omega} \mathbf{v}_i \mathbf{v}_i^T + \lambda I_K\right)^{-1} \left(\sum_{i : (u, i) \in \Omega} R_{ui} \mathbf{v}_i\right)
$$

**Implicit Feedback (BPR — Bayesian Personalized Ranking):** When you only observe clicks/views (no explicit 1–5 stars), optimize pairwise ranking $\max \sum_{(u, i^+, i^-)} \log \sigma(\hat{R}_{ui^+} - \hat{R}_{ui^-})$ so observed items $i^+$ rank above sampled unobserved items $i^-$.

---

## 3. Graphical Models: Bayesian Networks (DAGs) & MRFs (Chapter 23)

### 3.1 Directed Graphical Models (DAGs) & d-Separation
A DAG factorizes the joint distribution via topological order:

$$
p(\mathbf{x}_{1:D}) = \prod_{i=1}^D p\big(x_i \mid \mathbf{x}_{\text{pa}(i)}\big)
$$

Because each factor is a normalized conditional $\sum_{x_i} p(x_i \mid \mathbf{x}_{\text{pa}(i)}) = 1$, **no global partition function $Z$ is needed** ($Z \equiv 1$)!

```mermaid
flowchart LR
    subgraph Chain["Chain: X -> Z -> Y (Z observed BLOCKS path)"]
        CX["X"] --> CZ["Z"] --> CY["Y"]
    end
    subgraph Fork["Fork: X <- Z -> Y (Z observed BLOCKS path)"]
        FZ["Z"] --> FX["X"]
        FZ --> FY["Y"]
    end
    subgraph Collider["Collider: X -> Z <- Y (Z observed OPENS path!)"]
        KX["X"] --> KZ["Z"]
        KY["Y"] --> KZ
    end
```

**d-Separation Rules ($A \perp B \mid C$):** A path between $A$ and $B$ is **blocked** by conditioning set $C$ iff it contains at least one triple such that:
1. **Chain** ($X \to Z \to Y$) or **Fork** ($X \leftarrow Z \to Y$) where middle node **$Z \in C$**; OR
2. **Collider / V-structure** ($X \to Z \leftarrow Y$) where **neither $Z$ nor any descendant of $Z$ is in $C$**!
   *(When $Z \in C$, a collider path **OPENS**—producing the famous **Explaining Away** phenomenon!)*

### 3.2 Undirected Graphical Models (MRFs) & Hammersley-Clifford
An MRF represents a positive distribution $p(\mathbf{x}) > 0$ over an undirected graph $G = (V, E)$ as a product of non-negative **potential functions** $\psi_c(\mathbf{x}_c)$ over maximal cliques $c \in \mathcal{C}$:

$$
p(\mathbf{x}) = \frac{1}{Z} \prod_{c \in \mathcal{C}} \psi_c(\mathbf{x}_c) = \frac{1}{Z}\exp\big(-E(\mathbf{x})\big), \qquad Z = \sum_{\mathbf{x}} \prod_{c \in \mathcal{C}} \psi_c(\mathbf{x}_c)
$$

- **Markov Blanket in an MRF:** Simply the node's immediate graph neighbors $\mathcal{N}(i)$!
- **Markov Blanket in a DAG:** Parents $\text{pa}(i)$, children $\text{ch}(i)$, **and co-parents** (other parents of its children, because of colliders!).
- **Inference:** Exact inference on trees runs in $O(D K^2)$ via **Belief Propagation (Sum-Product / Max-Product)**; loopy graphs require Variational Inference or MCMC (Vol. 2).

---

## 4. Worked Numericals

### Numerical 1: Exact "Explaining Away" Calculation
Consider `Sprinkler (S) -> WetGrass (W) <- Rain (R)` with independent priors $P(S=1) = 0.2$, $P(R=1) = 0.3$, and noisy-OR / deterministic OR $W = S \lor R$.
1. **Before seeing $W$:** $P(S=1) = 0.2$ and $P(S=1 \mid R=1) = 0.2$ (marginally independent!).
2. **Observe $W = 1$:**
   $$P(W=1) = 1 - P(S=0, R=0) = 1 - (0.8)(0.7) = 1 - 0.56 = 0.44$$
   $$P(S=1 \mid W=1) = \frac{P(S=1, W=1)}{P(W=1)} = \frac{0.20}{0.44} \approx \mathbf{0.4545}$$
3. **Now also observe $R = 1$:** Since $R=1$ already guarantees $W=1$, knowing $R=1$ **explains away** the wet grass, dropping $P(S=1 \mid W=1, R=1) = P(S=1) = \mathbf{0.20}$!

---

## 5. Common Pitfalls & Summary Checklist

- **Pitfall 1 — Forgetting Co-Parents in a DAG Markov Blanket:** In a Bayesian Network, node $X$'s Markov blanket is NOT just its parents and children—you *must* include the other parents of $X$'s children because conditioning on a shared child opens the collider!
- **Checklist:** [ ] Derive the ALS closed-form Ridge update; [ ] Master all 3 d-separation motifs & Explaining Away; [ ] Run [ch22_23_pgm_pytorch.py](ch22_23_pgm_pytorch.py).
