# The Elements of Statistical Learning (ESL, 2nd Ed.) — Hastie, Tibshirani & Friedman

> **Reference:** Trevor Hastie, Robert Tibshirani, Jerome Friedman, *The Elements of Statistical Learning: Data Mining, Inference, and Prediction* (2nd Ed., Springer)  
> **Scope:** End-to-end statistical learning theory and algorithms across Chapters 1–18—from linear regression, shrinkage, and linear classification to splines, model selection, boosting, SVMs, unsupervised learning, random forests, graphical models, and high-dimensional ($p \gg N$) inference.

---

## Visual Learning Roadmap

```mermaid
flowchart LR
    P1["Prerequisites (Linear Algebra, Stats, Convex Opt)"] --> M1["01: Ch 1-3 (Linear Models and Shrinkage)"]
    M1 --> M2["02: Ch 4 (Linear Classification)"]
    M1 --> M3["03: Ch 5-6 (Splines and Kernel Smoothing)"]
    M2 --> M4["04: Ch 7-8 (Model Selection, Bootstrap, EM)"]
    M3 --> M4
    M4 --> M5["05: Ch 9-10 (Trees and Boosting)"]
    M4 --> M6["06: Ch 11-12 (Neural Nets and SVMs)"]
    M4 --> M7["07: Ch 13-14 (Unsupervised: PCA, ICA, Clustering)"]
    M5 --> M8["08: Ch 15-18 (Random Forests, Graphs, High-Dim)"]
    M6 --> M8
    M7 --> M8
```

---

## Prerequisites & Knowledge-Base Cross-Links

| Relationship | Module | Focus & Why It Connects |
| :--- | :--- | :--- |
| **Prerequisite** | [Strang — Linear Algebra](../AI-Linear-Algebra-Gilbert-Strang/README.md) | SVD, QR/Cholesky, eigendecomposition, and projections underpinning OLS, Ridge, LDA, and PCA |
| **Prerequisite** | [Wasserman — All of Statistics](../AI-Statistics-Wasserman-All-of-Statistics/README.md) | MLE, bias-variance tradeoff, bootstrap, EM, and hypothesis testing (FDR) |
| **Prerequisite** | [Boyd & Vandenberghe — Convex Optimization](../AI-Convex-Optimization-Boyd-Vandenberghe/README.md) | KKT conditions, Lagrangian duality, and convex penalties (Lasso, SVM, Graphical Lasso) |
| **Next Companion** | [Bishop — Deep Learning (2024)](../AI-Deep-Learning-Bishop-Foundations-2024/README.md) | Modern deep architectures extending Ch. 11 MLPs and regularization |
| **Next Companion** | [Sutton & Barto — Reinforcement Learning](../AI-Reinforcement-Learning-Sutton-and-Barto/README.md) | Function approximation and sequential decision-making beyond supervised/unsupervised learning |

---

## Module Roadmap (Chapters 1–18)

| Mod | Book Chapters | Core Statistical Learning Topics | Notes | Numericals | Python Lab |
| :---: | :--- | :--- | :---: | :---: | :---: |
| **01** | **Ch 1–3: Linear Models & Shrinkage** | OLS vs. $k$-NN, Curse of Dimensionality, Bias-Variance, Ridge, Lasso, LARS | [01-Chapter-Notes.md](Ch01-03-Linear-Models-and-Shrinkage/01-Chapter-Notes.md) | [02-Solved-Numericals.md](Ch01-03-Linear-Models-and-Shrinkage/02-Solved-Numericals.md) | [ch01_03_shrinkage.py](Ch01-03-Linear-Models-and-Shrinkage/ch01_03_shrinkage.py) |
| **02** | **Ch 4: Linear Classification** | LDA, QDA, Logistic Regression, IRLS / Newton-Raphson, Separating Hyperplanes | [01-Chapter-Notes.md](Ch04-Linear-Classification-LDA-Logistic/01-Chapter-Notes.md) | [02-Solved-Numericals.md](Ch04-Linear-Classification-LDA-Logistic/02-Solved-Numericals.md) | [ch04_classification.py](Ch04-Linear-Classification-LDA-Logistic/ch04_classification.py) |
| **03** | **Ch 5–6: Splines & Kernel Smoothing** | Cubic & Natural Splines, Smoothing Splines, Effective DoF, Nadaraya-Watson, Local Linear (LOESS) | [01-Chapter-Notes.md](Ch05-06-Basis-Splines-and-Kernel-Smoothing/01-Chapter-Notes.md) | [02-Solved-Numericals.md](Ch05-06-Basis-Splines-and-Kernel-Smoothing/02-Solved-Numericals.md) | [ch05_06_smoothing.py](Ch05-06-Basis-Splines-and-Kernel-Smoothing/ch05_06_smoothing.py) |
| **04** | **Ch 7–8: Model Selection & EM** | Training Optimism, $C_p$/AIC/BIC, $K$-Fold CV, Bootstrap, Bagging, EM Algorithm | [01-Chapter-Notes.md](Ch07-08-Model-Selection-Bootstrap-and-EM/01-Chapter-Notes.md) | [02-Solved-Numericals.md](Ch07-08-Model-Selection-Bootstrap-and-EM/02-Solved-Numericals.md) | [ch07_08_selection_em.py](Ch07-08-Model-Selection-Bootstrap-and-EM/ch07_08_selection_em.py) |
| **05** | **Ch 9–10: Trees & Boosting** | CART Regression & Classification (Gini/Deviance), AdaBoost Exponential Loss, Gradient Boosting | [01-Chapter-Notes.md](Ch09-10-Additive-Models-Trees-and-Boosting/01-Chapter-Notes.md) | [02-Solved-Numericals.md](Ch09-10-Additive-Models-Trees-and-Boosting/02-Solved-Numericals.md) | [ch09_10_boosting.py](Ch09-10-Additive-Models-Trees-and-Boosting/ch09_10_boosting.py) |
| **06** | **Ch 11–12: Neural Nets & SVMs** | MLP & Backprop, Weight Decay, Soft-Margin SVM, Hinge Loss, Kernel Trick, SVR | [01-Chapter-Notes.md](Ch11-12-Neural-Nets-and-SVMs/01-Chapter-Notes.md) | [02-Solved-Numericals.md](Ch11-12-Neural-Nets-and-SVMs/02-Solved-Numericals.md) | [ch11_12_svm_nn.py](Ch11-12-Neural-Nets-and-SVMs/ch11_12_svm_nn.py) |
| **07** | **Ch 13–14: Unsupervised Learning** | $k$-Means, Hierarchical Clustering, Graph Laplacian & Spectral Clustering, PCA vs. ICA | [01-Chapter-Notes.md](Ch13-14-Unsupervised-PCA-ICA-Clustering/01-Chapter-Notes.md) | [02-Solved-Numericals.md](Ch13-14-Unsupervised-PCA-ICA-Clustering/02-Solved-Numericals.md) | [ch13_14_unsupervised.py](Ch13-14-Unsupervised-PCA-ICA-Clustering/ch13_14_unsupervised.py) |
| **08** | **Ch 15–18: Random Forests & High-Dim** | Random Forests & OOB Error, Gaussian Graphical Models (Graphical Lasso), $p \gg N$ Learning & FDR | [01-Chapter-Notes.md](Ch15-18-Random-Forests-Graphs-and-HighDim/01-Chapter-Notes.md) | [02-Solved-Numericals.md](Ch15-18-Random-Forests-Graphs-and-HighDim/02-Solved-Numericals.md) | [ch15_18_rf_highdim.py](Ch15-18-Random-Forests-Graphs-and-HighDim/ch15_18_rf_highdim.py) |
