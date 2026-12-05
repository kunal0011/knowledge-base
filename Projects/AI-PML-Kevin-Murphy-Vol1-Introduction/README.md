# Kevin P. Murphy — *Probabilistic Machine Learning: An Introduction* (Vol. 1)

> **Reference:** Kevin P. Murphy, *Probabilistic Machine Learning: An Introduction* (MIT Press, 2022)  
> **Style:** Chapter-by-chapter mathematical derivations, key intuitions, worked numericals, interactive quizzes with full solutions, and PyTorch verification labs.

---

## Course / Book Architecture (Parts I–V, Chapters 1–23)

| Module | Book Chapters | Core Mathematical Topics | Companion Lab |
| :--- | :--- | :--- | :--- |
| **01** | Ch 1–3: Probability | Bayes' Rule, Univariate/Multivariate Gaussians, Exponential Families, Change of Variables | [ch01_03_prob_pytorch.py](Ch01-03-Probability-and-Distributions/ch01_03_prob_pytorch.py) |
| **02** | Ch 4–6: Statistics, Decision & Info Theory | MLE/MAP, Conjugate Priors, Bayes Risk, Hypothesis Testing, KL, Mutual Information | [ch04_06_stats_info_pytorch.py](Ch04-06-Statistics-Decision-InfoTheory/ch04_06_stats_info_pytorch.py) |
| **03** | Ch 7–8: Linear Algebra & Optimization | SVD, Woodbury Identity, Convexity, SGD/Adam, L-BFGS, KKT Conditions | [ch07_08_opt_pytorch.py](Ch07-08-LinearAlgebra-and-Optimization/ch07_08_opt_pytorch.py) |
| **04** | Ch 9–11: Linear & Generalized Linear Models | LDA/QDA, Logistic/Softmax Regression, IRLS, Ridge/Lasso, Bayesian Linear Regression | [ch09_11_linear_models_pytorch.py](Ch09-11-Linear-and-Generalized-Models/ch09_11_linear_models_pytorch.py) |
| **05** | Ch 12–15: Deep Neural Networks | MLPs, Backprop, CNNs, ResNets, RNNs/LSTM, Self-Attention & Transformers | [ch12_15_deep_nets_pytorch.py](Ch12-15-Deep-Neural-Networks/ch12_15_deep_nets_pytorch.py) |
| **06** | Ch 16–18: Kernels & Gaussian Processes | Representer Theorem, RBF/Mercer Kernels, Exact GP Posterior & Marginal Likelihood | [ch16_18_kernels_gp_pytorch.py](Ch16-18-Kernels-and-Gaussian-Processes/ch16_18_kernels_gp_pytorch.py) |
| **07** | Ch 19–21: Learning Theory, PCA & EM | PAC/VC Bounds, Rademacher Complexity, Probabilistic PCA, GMMs & EM Derivation | [ch19_21_theory_pca_em_pytorch.py](Ch19-21-LearningTheory-PCA-and-EM/ch19_21_theory_pca_em_pytorch.py) |
| **08** | Ch 22–23: Recommenders & Graphical Models | Matrix Factorization, DAGs / d-Separation, Markov Random Fields, Belief Propagation | [ch22_23_pgm_pytorch.py](Ch22-23-Recommenders-and-Graphical-Models/ch22_23_pgm_pytorch.py) |

---

## How to Study This Module

1. **Read** `01-Chapter-Notes.md` in each folder: focus on the *Geometric/Probabilistic Intuition* before working through the *Exact Derivations*.
2. **Solve** the *Worked Numericals* by hand, then test yourself on `02-Quiz-and-Solutions.md`.
3. **Run** the companion `*.py` PyTorch lab to verify every theoretical identity numerically.
