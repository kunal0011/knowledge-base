# Introduction to Linear Algebra — Gilbert Strang (Complete Chapter-by-Chapter Mastery)

> **Reference:** Gilbert Strang, *Introduction to Linear Algebra* (MIT / Wellesley-Cambridge Press, 5th/6th Ed.)  
> **Structure:** All **12 Chapters**, each with full conceptual & theoretical notes (`01-Chapter-Notes.md`), comprehensive multi-variety numerical solved examples (`02-Solved-Numericals.md`), and executable NumPy verification labs (`chXX_*.py`).  
> **Quality Guarantee:** Every chapter has undergone mathematical + LaTeX formatting ultra-review, and every worked numerical is verified in Python.

---

## Chapter-by-Chapter Index

| Ch | Title | Core Strang Themes | Notes | Solved Numericals | Python Lab |
| :---: | :--- | :--- | :---: | :---: | :---: |
| **01** | **Introduction to Vectors** | Linear combinations, dot product, lengths, angles, $Ax$ as column combination | [Notes](Ch01-Introduction-to-Vectors/01-Chapter-Notes.md) | [Numericals](Ch01-Introduction-to-Vectors/02-Solved-Numericals.md) | [ch01_vectors.py](Ch01-Introduction-to-Vectors/ch01_vectors.py) |
| **02** | **Solving Linear Equations** | Row vs. Column picture, elimination $E_{ij}$, $A = LU$, $PA = LU$, Gauss-Jordan $A^{-1}$ | [Notes](Ch02-Solving-Linear-Equations/01-Chapter-Notes.md) | [Numericals](Ch02-Solving-Linear-Equations/02-Solved-Numericals.md) | [ch02_elimination.py](Ch02-Solving-Linear-Equations/ch02_elimination.py) |
| **03** | **Vector Spaces and Subspaces** | Nullspace $N(A)$, RREF $R$, $x = x_p + x_n$, independence, basis, 4 Subspaces (Part I) | [Notes](Ch03-Vector-Spaces-and-Subspaces/01-Chapter-Notes.md) | [Numericals](Ch03-Vector-Spaces-and-Subspaces/02-Solved-Numericals.md) | [ch03_subspaces.py](Ch03-Vector-Spaces-and-Subspaces/ch03_subspaces.py) |
| **04** | **Orthogonality** | Four Subspaces Orthogonality (Part II), Projections $P$, Least Squares $A^\top A \hat{x} = A^\top b$, Gram-Schmidt $A = QR$ | [Notes](Ch04-Orthogonality/01-Chapter-Notes.md) | [Numericals](Ch04-Orthogonality/02-Solved-Numericals.md) | [ch04_orthogonality.py](Ch04-Orthogonality/ch04_orthogonality.py) |
| **05** | **Determinants** | 3 defining rules, 10 properties, big formula (permutations), cofactors, Cramer's rule, volume | [Notes](Ch05-Determinants/01-Chapter-Notes.md) | [Numericals](Ch05-Determinants/02-Solved-Numericals.md) | [ch05_determinants.py](Ch05-Determinants/ch05_determinants.py) |
| **06** | **Eigenvalues and Eigenvectors** | $Ax = \lambda x$, diagonalization $S\Lambda S^{-1}$, $du/dt = Au$, $e^{At}$, Spectral Theorem $Q\Lambda Q^\top$, Positive Definite ($x^\top A x > 0$) | [Notes](Ch06-Eigenvalues-and-Eigenvectors/01-Chapter-Notes.md) | [Numericals](Ch06-Eigenvalues-and-Eigenvectors/02-Solved-Numericals.md) | [ch06_eigenvalues.py](Ch06-Eigenvalues-and-Eigenvectors/ch06_eigenvalues.py) |
| **07** | **The Singular Value Decomposition (SVD)** | $A = U \Sigma V^\top$, 4 subspaces via $U, V$, Eckart-Young rank-$k$ compression, Polar Decomposition, PCA via SVD | [Notes](Ch07-Singular-Value-Decomposition/01-Chapter-Notes.md) | [Numericals](Ch07-Singular-Value-Decomposition/02-Solved-Numericals.md) | [ch07_svd.py](Ch07-Singular-Value-Decomposition/ch07_svd.py) |
| **08** | **Linear Transformations** | Linear maps $T(v)$, matrix in arbitrary bases, similarity $B = M^{-1}AM$, Pseudoinverse $A^+ = V \Sigma^+ U^\top$ | [Notes](Ch08-Linear-Transformations/01-Chapter-Notes.md) | [Numericals](Ch08-Linear-Transformations/02-Solved-Numericals.md) | [ch08_transformations.py](Ch08-Linear-Transformations/ch08_transformations.py) |
| **09** | **Complex Vectors and Matrices** | Complex inner product $z^H w$, Hermitian ($A^H = A$), Unitary ($U^H U = I$), Fourier Matrix $F_n$ & FFT | [Notes](Ch09-Complex-Vectors-and-Matrices/01-Chapter-Notes.md) | [Numericals](Ch09-Complex-Vectors-and-Matrices/02-Solved-Numericals.md) | [ch09_complex_fft.py](Ch09-Complex-Vectors-and-Matrices/ch09_complex_fft.py) |
| **10** | **Applications** | Incidence matrices & Graph Laplacian $A^\top C A$, Markov matrices, Linear Programming, Fourier series, Graphics, Cryptography | [Notes](Ch10-Applications/01-Chapter-Notes.md) | [Numericals](Ch10-Applications/02-Solved-Numericals.md) | [ch10_applications.py](Ch10-Applications/ch10_applications.py) |
| **11** | **Numerical Linear Algebra** | Partial pivoting $PA = LU$, flop counts, matrix norms, condition number $\kappa(A)$, Jacobi/Gauss-Seidel/CG | [Notes](Ch11-Numerical-Linear-Algebra/01-Chapter-Notes.md) | [Numericals](Ch11-Numerical-Linear-Algebra/02-Solved-Numericals.md) | [ch11_numerical_la.py](Ch11-Numerical-Linear-Algebra/ch11_numerical_la.py) |
| **12** | **Linear Algebra in Probability & Statistics** | Mean, variance, covariance matrices $\Sigma$, multivariate Gaussian, Weighted Least Squares & Kalman Filter | [Notes](Ch12-Linear-Algebra-in-Probability-and-Statistics/01-Chapter-Notes.md) | [Numericals](Ch12-Linear-Algebra-in-Probability-and-Statistics/02-Solved-Numericals.md) | [ch12_prob_stats.py](Ch12-Linear-Algebra-in-Probability-and-Statistics/ch12_prob_stats.py) |

---

## Cross-Links in This Knowledge Base
- [Mathematics for Machine Learning (Deisenroth, Faisal, Ong)](../AI-Mathematics-for-Machine-Learning/README.md)
- [NPTEL Mathematics for ML (IISc Prathosh)](../AI-NPTEL-Mathematics-for-ML-IISc-Prathosh/README.md)
- [Problems: 05-Mathematics](../Coding-Problems/05-Mathematics/README.md)
- [AI Math Curriculum](../AI-Math/00_index_and_tracker.md)
