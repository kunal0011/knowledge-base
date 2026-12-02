# Chapters 22–23: Recommender Systems and Probabilistic Graphical Models (DAGs & MRFs)

> **Book:** Kevin P. Murphy, *Probabilistic Machine Learning: An Introduction* (Vol. 1), Part V (Ch. 22–23)  
> **Companion Lab:** [ch22_23_pgm_pytorch.py](ch22_23_pgm_pytorch.py)

---

## 1. Key Intuition (Ch. 22–23)

- **Recommender Systems (Ch. 22):** Collaborative filtering models an incomplete user-item matrix $R \in \mathbb{R}^{U \times M}$ via **low-rank Matrix Factorization** $R_{ui} \approx \mu + b_u + b_i + \mathbf{u}_u^T \mathbf{v}_i$ (with Alternating Least Squares or SGD over observed entries $\Omega$).
- **Probabilistic Graphical Models (Ch. 23):** A joint distribution over 100 binary variables requires $2^{100} - 1$ parameters without structure! Graphs encode **conditional independence** to factorize $p(\mathbf{x})$ compactly:
  - **Directed Graphical Models (Bayesian Networks / DAGs):** $p(\mathbf{x}) = \prod_{i=1}^D p(x_i \mid \text{pa}(x_i))$.
  - **Undirected Graphical Models (Markov Random Fields / MRFs):** $p(\mathbf{x}) = \frac{1}{Z}\prod_{c \in \mathcal{C}} \psi_c(\mathbf{x}_c)$ over maximal cliques $c$ (Hammersley-Clifford Theorem).

---

## 2. Rigorous Mathematical Formulations

### 2.1 d-Separation in Bayesian Networks (Three Canonical Motifs)
How do we read conditional independence $A \perp B \mid C$ from a DAG? Check every undirected path between $A$ and $B$ via the **3 motifs**:
1. **Chain ($X \to Z \to Y$):** $X \perp Y \mid Z$ (conditioning on $Z$ **blocks** the path).
2. **Fork / Common Cause ($X \leftarrow Z \to Y$):** $X \perp Y \mid Z$ (conditioning on $Z$ **blocks** the path).
3. **Collider / V-structure ($X \to Z \leftarrow Y$):** Marginally $X \perp Y$ (the path is **blocked** when $Z$ is unobserved!), **BUT** conditioning on $Z$ (or any descendant of $Z$) **OPENS** the path (**Explaining Away**!).
   *Classic example:* `Sprinkler -> WetGrass <- Rain`. Knowing `WetGrass=1` and `Rain=1` explains away `Sprinkler=1`, making `Sprinkler` and `Rain` dependent!

### 2.2 Regularized Matrix Factorization Loss
$$\min_{\{\mathbf{u}_u, \mathbf{v}_i\}} \; \sum_{(u, i) \in \Omega} \big(R_{ui} - \mathbf{u}_u^T \mathbf{v}_i\big)^2 + \lambda \left(\sum_u \|\mathbf{u}_u\|_2^2 + \sum_i \|\mathbf{v}_i\|_2^2\right)$$
Fixing $\{\mathbf{v}_i\}$ turns each $\mathbf{u}_u$ update into an independent Ridge Regression problem (**Alternating Least Squares / ALS**)!

---

## 3. Worked Numericals

### Numerical 1: Parameter Count Savings in a Markov Chain DAG
For 10 binary variables $X_1, \dots, X_{10}$, compare the parameters needed for:
1. An unstructured joint distribution: $2^{10} - 1 = \mathbf{1,023}$ parameters.
2. A first-order Markov chain $X_1 \to X_2 \to \dots \to X_{10}$: $1$ parameter for $P(X_1=1)$ plus $2$ parameters each for $P(X_t=1 \mid X_{t-1} \in \{0, 1\})$ ($t=2,\dots,10$) $= 1 + 9 \times 2 = \mathbf{19}$ parameters!

---

## 4. Checklist
- [ ] Apply d-separation rules (chain, fork, and collider explaining-away) to any DAG.
- [ ] Derive the Alternating Least Squares (ALS) update for Matrix Factorization.
- [ ] Run [ch22_23_pgm_pytorch.py](ch22_23_pgm_pytorch.py) to verify Matrix Factorization and collider explaining-away numerically.
