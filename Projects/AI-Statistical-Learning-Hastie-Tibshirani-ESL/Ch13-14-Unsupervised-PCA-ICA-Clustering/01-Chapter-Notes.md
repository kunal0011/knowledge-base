# Chapters 13–14: Unsupervised Learning ($k$-Means, PCA, ICA & Spectral Clustering)

| Field | Details |
| :--- | :--- |
| **Module** | [ESL Module Index](../README.md) |
| **Book Chapters** | Hastie, Tibshirani, Friedman, *ESL* (2nd Ed.), Ch. 13–14 |
| **Prerequisites** | [Ch 7–8: Model Selection & EM](../Ch07-08-Model-Selection-Bootstrap-and-EM/01-Chapter-Notes.md), [Linear Algebra (Strang)](../../AI-Linear-Algebra-Gilbert-Strang/README.md) |
| **Companion Lab** | [ch13_14_unsupervised.py](ch13_14_unsupervised.py) |
| **Solved Numericals** | [02-Solved-Numericals.md](02-Solved-Numericals.md) |
| **Key Concepts** | $k$-Means (Lloyd's Algorithm), Hierarchical Clustering, Graph Laplacian $\mathbf{L} = \mathbf{D} - \mathbf{W}$, Spectral Clustering, PCA vs. ICA, Non-Gaussianity |

---

## 1. Chapter Overview & Visual Architecture

Chapters 13–14 shift from predicting a target $Y$ to discovering structure in unlabeled data $\mathbf{X} \in \mathbb{R}^{N \times p}$. They cover prototype/connectivity clustering (**$k$-Means**, **Hierarchical**, **Spectral Clustering**) and linear latent-factor representations (**PCA** for maximum orthogonal variance vs. **ICA** for statistically independent non-Gaussian sources).

```mermaid
flowchart LR
    X["Unlabeled Data X (N x p)"] --> Clust["Clustering"]
    X --> DimRed["Latent Factor / Dim Reduction"]
    Clust --> KM["k-Means (Spherical Euclidean Clusters)"]
    Clust --> Spec["Spectral Clustering (Bottom K Eigenvectors of L = D - W)"]
    DimRed --> PCA["PCA (Orthogonal Max-Variance, 2nd-Order)"]
    DimRed --> ICA["ICA (Independent Non-Gaussian Sources, Higher-Order)"]
```

---

## 2. Beginner Intuition ("Why This Exists")

- **Why $k$-Means fails on non-convex shapes:** $k$-Means assigns points to their nearest centroid in Euclidean space, so it can only carve out convex Voronoi cells—it completely fails on two concentric rings or intertwined spirals. **Spectral Clustering** solves this by building a neighborhood similarity graph and cutting weak edges via the Graph Laplacian.
- **Why PCA isn't enough for blind source separation:** Imagine two microphones recording two speakers at a cocktail party ($\mathbf{X} = \mathbf{A}\mathbf{S}$). PCA finds *uncorrelated* orthogonal axes, which can still mix both speakers! **ICA** uses higher-order statistics (non-Gaussianity) to recover the *statistically independent* original voices, even when the mixing matrix $\mathbf{A}$ is non-orthogonal.

---

## 3. Core Mathematics & Derivations

Let $\mathbf{X} \in \mathbb{R}^{N \times p}$ be the centered data matrix, $\mathbf{W} \in \mathbb{R}_{\ge 0}^{N \times N}$ a symmetric similarity matrix, and $\mathbf{D} = \operatorname{diag}(d_i)$ with $d_i = \sum_{j=1}^N w_{ij}$.

### 3.1 Clustering: $k$-Means, Hierarchical & Spectral (Ch. 13–14)

- **$k$-Means:** Minimize within-cluster sum of squares over cluster assignments $C(i) \in \{1, \dots, K\}$ and centroids $\mathbf{m}_k \in \mathbb{R}^p$:

$$
\min_{C, \{\mathbf{m}_k\}} \sum_{k=1}^K \sum_{C(i)=k} \Vert \mathbf{x}_i - \mathbf{m}_k \Vert_2^2
$$

  Solved via alternating Lloyd's steps: (1) assign each $\mathbf{x}_i$ to nearest $\mathbf{m}_k$, (2) recompute $\mathbf{m}_k = \frac{1}{N_k}\sum_{C(i)=k} \mathbf{x}_i$.
- **Spectral Clustering:** Construct similarity matrix $\mathbf{W}$, degree matrix $\mathbf{D}$, and **Graph Laplacian**:

$$
\mathbf{L} = \mathbf{D} - \mathbf{W} \in \mathbb{R}^{N \times N}
$$

  Take the bottom $K$ eigenvectors of $\mathbf{L}$ (corresponding to the $K$ smallest eigenvalues, capturing nearly disconnected components) to form $\mathbf{U} \in \mathbb{R}^{N \times K}$, and run $k$-means on the rows of $\mathbf{U}$.

### 3.2 PCA vs. ICA (Chapter 14)

- **PCA:** Finds **orthogonal** directions $\mathbf{v}_1, \dots, \mathbf{v}_q \in \mathbb{R}^p$ maximizing projected variance $\mathbf{v}^\top (\frac{1}{N}\mathbf{X}^\top \mathbf{X}) \mathbf{v}$ (decorrelates 2nd-order covariance).
- **ICA (Independent Component Analysis):** Models $\mathbf{X}^\top = \mathbf{A}\mathbf{S}$ where $\mathbf{S} \in \mathbb{R}^{p \times N}$ has **statistically independent, non-Gaussian** rows (Cocktail Party Problem). After whitening $\mathbf{X}$, ICA finds an orthogonal unmixing matrix $\mathbf{W}_{\text{ICA}}$ by maximizing non-Gaussianity (kurtosis / negentropy).
  *(Why PCA fails at ICA: isotropic Gaussian distributions are rotation-invariant, so 2nd-order covariance only identifies sources up to an arbitrary rotation unless sources are non-Gaussian!)*

### 3.3 Step-by-Step "Trivial" Details Explained

- **Why do the bottom eigenvectors of Graph Laplacian $\mathbf{L} = \mathbf{D} - \mathbf{W}$ separate clusters?**
  For any vector $\mathbf{f} \in \mathbb{R}^N$:

$$
\mathbf{f}^\top \mathbf{L} \mathbf{f} = \sum_{i=1}^N d_i f_i^2 - \sum_{i,j=1}^N w_{ij} f_i f_j = \frac{1}{2}\sum_{i,j=1}^N w_{ij}(f_i - f_j)^2
$$

  Making $\mathbf{f}^\top \mathbf{L} \mathbf{f}$ small forces strongly connected nodes ($w_{ij}$ large) to have nearly identical coordinates $f_i \approx f_j$, while allowing weak cuts ($w_{ij} \approx 0$) to jump between clusters! In particular, the multiplicity of eigenvalue $0$ equals the exact number of connected components.

---

## 4. Algorithms, Failure Modes & Edge Cases

### Spectral Clustering Pipeline
1. Build $k$-NN or Gaussian similarity graph $w_{ij} = \exp(-\Vert \mathbf{x}_i - \mathbf{x}_j \Vert_2^2 / (2\sigma^2))$.
2. Form $\mathbf{L} = \mathbf{D} - \mathbf{W}$ (or normalized $\mathbf{L}_{\text{sym}} = \mathbf{D}^{-1/2} \mathbf{L} \mathbf{D}^{-1/2}$).
3. Compute the $K$ smallest eigenvectors $\mathbf{U} \in \mathbb{R}^{N \times K}$ (row-normalize for $\mathbf{L}_{\text{sym}}$) and run $k$-means.

### Failure Modes & Edge Cases
- **$k$-Means local minima & empty clusters:** Random initialization can trap Lloyd's algorithm in poor local minima; use **$k$-means++** seeding and multiple restarts.
- **Unscaled features in PCA / $k$-Means:** Both depend on Euclidean distance/variance; a feature measured in millimeters instead of meters will dominate the first PC and all cluster assignments unless standardized.
- **ICA identifiability limits:** ICA cannot recover the order or exact scale/sign of sources, and fails if more than one latent source is Gaussian.

---

## 5. Lab & Companion Walkthrough

- **Python Lab ([ch13_14_unsupervised.py](ch13_14_unsupervised.py)):** Constructs a 4-node graph with two disconnected 2-node cliques, computes the eigenvalues of $\mathbf{L} = \mathbf{D} - \mathbf{W}$, and verifies that exactly two eigenvalues equal $0.0$ (matching the 2 connected components).
- **Solved Numericals ([02-Solved-Numericals.md](02-Solved-Numericals.md)):**
  - *Type 1:* Executing one full Lloyd assignment + centroid update step in 2D $k$-Means.
  - *Type 2:* Constructing $\mathbf{L} = \mathbf{D} - \mathbf{W}$ and counting connected components from zero eigenvalues.

---

## 6. Summary & Key Takeaways

- **$k$-Means** minimizes within-cluster Euclidean variance via alternating assignment and centroid updates, but assumes convex clusters.
- **Spectral Clustering** embeds data into the bottom $K$ eigenvectors of the Graph Laplacian $\mathbf{L} = \mathbf{D} - \mathbf{W}$ to handle non-convex manifolds.
- **PCA** decorrelates 2nd-order covariance; **ICA** uses higher-order non-Gaussianity to recover statistically independent sources from linear mixtures.

---

← [Previous: Ch 11–12 — Neural Nets & SVMs](../Ch11-12-Neural-Nets-and-SVMs/01-Chapter-Notes.md) | [Module Index](../README.md) | [Next: Ch 15–18 — Random Forests, Graphs & High-Dim →](../Ch15-18-Random-Forests-Graphs-and-HighDim/01-Chapter-Notes.md)
