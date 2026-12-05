# Chapters 22–23: Quiz & Detailed Solutions

> **Topic:** Matrix Factorization, DAGs, d-Separation, Explaining Away & MRFs  
> **Instructions:** Solve all 4 questions before expanding the solutions.

---

### Question 1
In the collider (V-structure) Bayesian Network $X \to Z \leftarrow Y$ (where $X, Y$ have no other parents or edges), which statement is **TRUE**?
- (A) $X$ and $Y$ are marginally dependent, and become independent given $Z$.
- (B) $X$ and $Y$ are **marginally independent** ($X \perp Y$), but become **dependent** when conditioning on $Z$ ("explaining away").
- (C) $X \perp Y \mid Z$ holds.
- (D) Conditioning on $Z$ always blocks every path in a DAG.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
In a collider $X \to Z \leftarrow Y$, $p(x, y) = \sum_z p(x)p(y)p(z \mid x, y) = p(x)p(y)$, so $X \perp Y$ marginally. Once $Z$ is observed, $p(x, y \mid z) \propto p(x)p(y)p(z \mid x, y)$ couples $X$ and $Y$!

</details>

---

### Question 2
In a **Markov Random Field (MRF)** $p(\mathbf{x}) = \frac{1}{Z} \prod_{c \in \mathcal{C}} \psi_c(\mathbf{x}_c)$, what is the main computational bottleneck of MLE parameter learning?
- (A) Computing the **partition function** $Z = \sum_{\mathbf{x}} \prod_c \psi_c(\mathbf{x}_c)$ (and its gradient), which sums over exponentially many configurations.
- (B) The factors $\psi_c$ must be negative.
- (C) MRFs cannot represent cycles.
- (D) MRFs only work for directed graphs.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(A)**

**Step-by-Step Explanation:**
Unlike DAGs (which are locally normalized at every node so $Z = 1$), undirected MRFs require global normalization $Z$, which is generally `#P`-hard to compute and motivates Contrastive Divergence / Score Matching / MCMC in Vol. 2!

</details>

---

### Question 3 (Numerical)
In a Recommender System using Matrix Factorization with $U = 1{,}000$ users, $M = 500$ movies, and latent rank $K = 20$ (no biases), how many total parameters are in $U_{\text{mat}} \in \mathbb{R}^{1000 \times 20}$ and $V_{\text{mat}} \in \mathbb{R}^{500 \times 20}$?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`30,000`**

**Step-by-Step Explanation:**
$(1000 + 500) \times 20 = 1500 \times 20 = 30{,}000$ parameters (compared to $500{,}000$ entries in the full rating matrix!).

</details>

---

### Question 4 (Numerical)
In a collider $X \to Z \leftarrow Y$ with independent fair coins $P(X=1) = P(Y=1) = 0.5$ and deterministic OR gate $Z = X \lor Y$, compute $P(X=1 \mid Z=1)$ and $P(X=1 \mid Z=1, Y=1)$ to observe **explaining away**.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **$P(X=1 \mid Z=1) = 2/3 \approx 0.6667$, $P(X=1 \mid Z=1, Y=1) = 0.5$**

**Step-by-Step Explanation:**
- Out of 4 equally likely pairs $(X, Y) \in \{(0,0), (0,1), (1,0), (1,1)\}$, 3 give $Z=1$: $\{(0,1), (1,0), (1,1)\}$. Two of those 3 have $X=1$, so $P(X=1 \mid Z=1) = 2/3$.
- Once we also observe $Y=1$, $Y=1$ already explains $Z=1$, so $P(X=1 \mid Z=1, Y=1) = P(X=1) = 0.5$!

</details>
