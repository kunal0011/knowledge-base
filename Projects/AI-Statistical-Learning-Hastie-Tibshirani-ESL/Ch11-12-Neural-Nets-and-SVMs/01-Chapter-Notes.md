# Chapters 11–12: Neural Networks & Support Vector Machines

> **Reference:** Hastie, Tibshirani, Friedman, *ESL*, Ch. 11–12  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch11_12_svm_nn.py](ch11_12_svm_nn.py)

---

## 1. Neural Networks & Regularization (Chapter 11)

- Single-hidden-layer MLP: $f_k(x) = g_k(\beta_{0k} + \sum_{m=1}^M \beta_{mk} \sigma(\alpha_{0m} + \alpha_m^\top x))$.
- **Non-convexity & Symmetry:** Permuting hidden units gives identical outputs, so many equivalent local minima exist.
- **Early Stopping vs. Weight Decay:** Stopping gradient descent early implicitly shrinks small-eigenvalue directions just like $\ell_2$ weight decay!

---

## 2. Support Vector Machines & Kernels (Chapter 12)

- **Primal Soft-Margin SVM:** $\min_{\beta, \beta_0, \xi} \frac{1}{2}\|\beta\|_2^2 + C \sum_{i=1}^N \xi_i$ s.t. $y_i(x_i^\top \beta + \beta_0) \ge 1 - \xi_i, \; \xi_i \ge 0$.
- **Hinge Loss View:** Equivalent to $\min_{\beta, \beta_0} \sum_{i=1}^N [1 - y_i f(x_i)]_+ + \frac{\lambda}{2} \|\beta\|_2^2$ (with $\lambda = 1/C$).
- **Kernel Trick:** Dual depends only on inner products $\langle h(x_i), h(x_j) \rangle = K(x_i, x_j)$:
  - Polynomial: $(1 + \langle x, x' \rangle)^d$
  - RBF (Gaussian): $\exp(-\gamma \|x - x'\|_2^2)$ (infinite-dimensional RKHS!).
- **Support Vector Regression (SVR):** Uses $\epsilon$-insensitive loss $|y - f(x)|_\epsilon = \max(0, |y - f(x)| - \epsilon)$ (points inside the $\epsilon$-tube pay $0$ penalty!).

---

## 3. Step-by-Step "Trivial" Details Explained

- **Why is Hinge Loss $[1 - y f(x)]_+$ a *continuous convex upper bound* on 0–1 classification error $I(y f(x) < 0)$?**
  - When $y f(x) < 0$ (misclassified), $1 - y f(x) > 1$, which is $\ge 1 = I(y f(x) < 0)$!
  - When $y f(x) \ge 0$ (correct), $[1 - y f(x)]_+ \ge 0 = I(y f(x) < 0)$!
  And $\max(0, 1 - z)$ is the maximum of two linear functions, so it is **convex**!
