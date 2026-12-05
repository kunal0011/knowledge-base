# Kevin P. Murphy — *Probabilistic Machine Learning: An Introduction* (Vol. 1)

> **Reference:** Kevin P. Murphy, *Probabilistic Machine Learning: An Introduction* (MIT Press, 2022)  
> **Scope:** A complete mathematical and algorithmic foundation for modern machine learning—from probability, statistics, decision theory, and convex optimization to GLMs, deep neural networks, kernels, Gaussian processes, EM, and graphical models.

---

## Visual Learning Roadmap

```mermaid
flowchart LR
    Pre["Prerequisites: Prob / LinAlg / Opt / InfoTheory"] --> M01["01: Ch 1-3 Probability & Distributions"]
    M01 --> M02["02: Ch 4-6 Stats, Decision & Info Theory"]
    M02 --> M04["04: Ch 9-11 Linear & Generalized Models"]
    M03["03: Ch 7-8 Linear Algebra & Optimization"] --> M04
    M04 --> M05["05: Ch 12-15 Deep Neural Networks"]
    M03 --> M06["06: Ch 16-18 Kernels & Gaussian Processes"]
    M04 --> M06
    M02 --> M07["07: Ch 19-21 Learning Theory, PCA & EM"]
    M05 --> M07
    M07 --> M08["08: Ch 22-23 Recommenders & PGMs"]
    M08 --> Vol2["Vol. 2: Advanced Topics"]
```

---

## Prerequisites & Knowledge-Base Cross-Links

| Topic Area | Knowledge-Base Module | How It Supports Vol. 1 |
| :--- | :--- | :--- |
| **Probability Foundations** | [AI-Probability-Blitzstein-Hwang-Stat110](../AI-Probability-Blitzstein-Hwang-Stat110/README.md) | Conditioning, Bayes' rule, transformations, and classic distributions (Ch. 1–3) |
| **Linear Algebra** | [AI-Linear-Algebra-Gilbert-Strang](../AI-Linear-Algebra-Gilbert-Strang/README.md) | SVD, spectral theorem, positive definiteness, and projections (Ch. 7, 11, 20) |
| **Convex Optimization** | [AI-Convex-Optimization-Boyd-Vandenberghe](../AI-Convex-Optimization-Boyd-Vandenberghe/README.md) | Convexity, duality, KKT conditions, Newton/L-BFGS, and proximal methods (Ch. 8, 10) |
| **Information Theory** | [AI-Information-Theory-Cover-and-Thomas](../AI-Information-Theory-Cover-and-Thomas/README.md) | Entropy, KL divergence, mutual information, and data processing inequality (Ch. 6, 21) |
| **Core ML Mathematics** | [AI-Mathematics-for-Machine-Learning](../AI-Mathematics-for-Machine-Learning/README.md) | Matrix calculus, vector spaces, and optimization basics across all chapters |
| **Deep Learning Companion** | [AI-Deep-Learning-Bishop-Foundations-2024](../AI-Deep-Learning-Bishop-Foundations-2024/README.md) | Complementary deep-learning perspective for Ch. 12–15 |
| **Direct Sequel** | [AI-PML-Kevin-Murphy-Vol2-Advanced](../AI-PML-Kevin-Murphy-Vol2-Advanced/README.md) | Variational inference, MCMC, normalizing flows, diffusion, and RL |

---

## Module Roadmap (Parts I–V, Chapters 1–23)

| Module | Chapter Notes | Book Chapters | Core Mathematical Topics | Quiz & Solutions | Companion Lab |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **01** | [01-Chapter-Notes.md](Ch01-03-Probability-and-Distributions/01-Chapter-Notes.md) | Ch 1–3: Probability | Bayes' Rule, Univariate/Multivariate Gaussians, Linear-Gaussian Posterior, Exponential Families, Change of Variables | [02-Quiz-and-Solutions.md](Ch01-03-Probability-and-Distributions/02-Quiz-and-Solutions.md) | [ch01_03_prob_pytorch.py](Ch01-03-Probability-and-Distributions/ch01_03_prob_pytorch.py) |
| **02** | [01-Chapter-Notes.md](Ch04-06-Statistics-Decision-InfoTheory/01-Chapter-Notes.md) | Ch 4–6: Statistics, Decision & Info Theory | MLE/MAP, Conjugate Priors, Bayes Risk, Asymmetric Costs, Entropy, KL, Mutual Information | [02-Quiz-and-Solutions.md](Ch04-06-Statistics-Decision-InfoTheory/02-Quiz-and-Solutions.md) | [ch04_06_stats_info_pytorch.py](Ch04-06-Statistics-Decision-InfoTheory/ch04_06_stats_info_pytorch.py) |
| **03** | [01-Chapter-Notes.md](Ch07-08-LinearAlgebra-and-Optimization/01-Chapter-Notes.md) | Ch 7–8: Linear Algebra & Optimization | SVD, Woodbury Identity, Matrix Determinant Lemma, Convexity, SGD/Adam, L-BFGS, ISTA/FISTA | [02-Quiz-and-Solutions.md](Ch07-08-LinearAlgebra-and-Optimization/02-Quiz-and-Solutions.md) | [ch07_08_opt_pytorch.py](Ch07-08-LinearAlgebra-and-Optimization/ch07_08_opt_pytorch.py) |
| **04** | [01-Chapter-Notes.md](Ch09-11-Linear-and-Generalized-Models/01-Chapter-Notes.md) | Ch 9–11: Linear & Generalized Linear Models | LDA/QDA, Logistic/Softmax Regression, IRLS, Ridge/Lasso, Bayesian Linear Regression | [02-Quiz-and-Solutions.md](Ch09-11-Linear-and-Generalized-Models/02-Quiz-and-Solutions.md) | [ch09_11_linear_models_pytorch.py](Ch09-11-Linear-and-Generalized-Models/ch09_11_linear_models_pytorch.py) |
| **05** | [01-Chapter-Notes.md](Ch12-15-Deep-Neural-Networks/01-Chapter-Notes.md) | Ch 12–15: Deep Neural Networks | Canonical GLMs, MLPs, Backprop, ResNets, CNNs, RNNs/LSTM, Self-Attention & Transformers | [02-Quiz-and-Solutions.md](Ch12-15-Deep-Neural-Networks/02-Quiz-and-Solutions.md) | [ch12_15_deep_nets_pytorch.py](Ch12-15-Deep-Neural-Networks/ch12_15_deep_nets_pytorch.py) |
| **06** | [01-Chapter-Notes.md](Ch16-18-Kernels-and-Gaussian-Processes/01-Chapter-Notes.md) | Ch 16–18: Kernels & Gaussian Processes | Representer Theorem, RBF/Mercer Kernels, Exact GP Posterior & Marginal Likelihood, Random Forests & GBDT | [02-Quiz-and-Solutions.md](Ch16-18-Kernels-and-Gaussian-Processes/02-Quiz-and-Solutions.md) | [ch16_18_kernels_gp_pytorch.py](Ch16-18-Kernels-and-Gaussian-Processes/ch16_18_kernels_gp_pytorch.py) |
| **07** | [01-Chapter-Notes.md](Ch19-21-LearningTheory-PCA-and-EM/01-Chapter-Notes.md) | Ch 19–21: Learning Theory, PCA & EM | PAC/VC Bounds, Double Descent, Probabilistic PCA, GMMs & EM Derivation | [02-Quiz-and-Solutions.md](Ch19-21-LearningTheory-PCA-and-EM/02-Quiz-and-Solutions.md) | [ch19_21_theory_pca_em_pytorch.py](Ch19-21-LearningTheory-PCA-and-EM/ch19_21_theory_pca_em_pytorch.py) |
| **08** | [01-Chapter-Notes.md](Ch22-23-Recommenders-and-Graphical-Models/01-Chapter-Notes.md) | Ch 22–23: Recommenders & Graphical Models | Matrix Factorization, ALS, BPR, DAGs / d-Separation, Markov Random Fields, Belief Propagation | [02-Quiz-and-Solutions.md](Ch22-23-Recommenders-and-Graphical-Models/02-Quiz-and-Solutions.md) | [ch22_23_pgm_pytorch.py](Ch22-23-Recommenders-and-Graphical-Models/ch22_23_pgm_pytorch.py) |

---

## How to Study This Module

1. **Read** `01-Chapter-Notes.md` in each folder: build the *Beginner Intuition* first, then work through the *Core Mathematics & Derivations* and *Failure Modes*.
2. **Practice** with the *Worked Numericals* in the notes and test yourself on `02-Quiz-and-Solutions.md`.
3. **Run** the companion `*.py` PyTorch lab to verify every theoretical identity numerically.
