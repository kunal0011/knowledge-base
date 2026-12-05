# Chapters 13–14: Unsupervised Learning (k-Means, PCA, ICA & Spectral Clustering)

> **Reference:** Hastie, Tibshirani, Friedman, *ESL*, Ch. 13–14  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch13_14_unsupervised.py](ch13_14_unsupervised.py)

---

## 1. Clustering: $k$-Means, Hierarchical & Spectral (Ch. 13–14)

- **$k$-Means:** Minimize within-cluster sum of squares $\sum_{k=1}^K \sum_{C(i)=k} \|x_i - m_k\|_2^2$ via alternating Lloyd's steps (assign to nearest centroid $\to$ recompute centroids).
- **Spectral Clustering:** Build similarity matrix $W$ ($w_{ij} \ge 0$), degree matrix $D$, and **Graph Laplacian** $L = D - W$. Take the bottom $K$ eigenvectors of $L$ (corresponding to smallest eigenvalues, capturing nearly disconnected components!) and run $k$-means in that low-dimensional eigen-embedding!

---

## 2. PCA vs. ICA (Chapter 14)

- **PCA:** Finds **orthogonal** directions of maximum variance (decorrelates 2nd-order covariance $X^\top X$).
- **ICA (Independent Component Analysis):** Recovers **statistically independent, non-Gaussian** source signals $S$ from mixed observations $X = A S$ (Cocktail Party Problem!) by maximizing non-Gaussianity (kurtosis / negentropy). *(Why PCA fails at ICA: Gaussian distributions are rotation-invariant, so PCA only identifies sources up to rotation unless sources are non-Gaussian!)*

---

## 3. Step-by-Step "Trivial" Details Explained

- **Why do the bottom eigenvectors of Graph Laplacian $L = D - W$ separate clusters?**
  For any vector $f \in \mathbb{R}^N$, $f^\top L f = \frac{1}{2}\sum_{i,j} w_{ij}(f_i - f_j)^2$! Making $f^\top L f$ small forces strongly connected nodes ($w_{ij}$ large) to have nearly identical coordinates $f_i \approx f_j$, while allowing weak cuts ($w_{ij} \approx 0$) to jump between clusters!
