# Chapters 9–10: Additive Models, CART Trees & Boosting

| Field | Details |
| :--- | :--- |
| **Module** | [ESL Module Index](../README.md) |
| **Book Chapters** | Hastie, Tibshirani, Friedman, *ESL* (2nd Ed.), Ch. 9–10 |
| **Prerequisites** | [Ch 7–8: Model Selection, Bootstrap & EM](../Ch07-08-Model-Selection-Bootstrap-and-EM/01-Chapter-Notes.md) |
| **Companion Lab** | [ch09_10_boosting.py](ch09_10_boosting.py) |
| **Solved Numericals** | [02-Solved-Numericals.md](02-Solved-Numericals.md) |
| **Key Concepts** | GAMs, CART, Gini Index, Cross-Entropy / Deviance, AdaBoost.M1, Forward Stagewise Additive Modeling, Exponential Loss, Gradient Boosting (GBM) |

---

## 1. Chapter Overview & Visual Architecture

Chapters 9–10 introduce **tree-based models** and **boosting**, forming the backbone of modern tabular machine learning. Chapter 9 covers Generalized Additive Models (GAMs) and greedy recursive binary partitioning (**CART**), while Chapter 10 shows how **sequentially** fitting shallow trees to reweighted errors (**AdaBoost**) or negative loss gradients (**Gradient Boosting**) turns weak learners into high-accuracy committees.

```mermaid
flowchart LR
    Data["Training Data (X, y)"] --> CART["CART Greedy Binary Splits (Gini or Deviance)"]
    CART --> Weak["Shallow Tree / Stump G_m(x)"]
    Weak --> Ada["AdaBoost.M1: Exponential Loss Reweighting"]
    Weak --> GBM["Gradient Boosting: Fit Pseudo-Residuals r_im"]
    Ada --> Stage["Forward Stagewise Additive Model f_M(x)"]
    GBM --> Stage
```

---

## 2. Beginner Intuition ("Why This Exists")

- **Why single decision trees struggle:** A deep CART tree is easy to interpret and handles mixed feature types and nonlinear interactions automatically, but its greedy axis-aligned splits have **high variance**—changing one data point near the root can reshape the entire tree.
- **Bagging vs. Boosting mental model:**
  - **Bagging** (Ch. 8) grows *deep, low-bias* trees in parallel and averages them to reduce variance.
  - **Boosting** (Ch. 10) grows *shallow, high-bias* trees ("weak learners", e.g., depth-1 stumps) **sequentially**. Each new tree focuses exclusively on the mistakes made by the previous ensemble, driving **bias** down step by step!

---

## 3. Core Mathematics & Derivations

Let $\mathbf{X} \in \mathbb{R}^{N \times p}$ be the feature matrix, $\mathbf{y} \in \mathbb{R}^N$ the targets ($y_i \in \{-1, +1\}$ for binary AdaBoost), and $f_M(\mathbf{x}) = \sum_{m=1}^M \beta_m b(\mathbf{x}; \gamma_m)$ an additive expansion.

### 3.1 CART Decision Trees & Impurity Measures (Chapter 9)

- **Regression Trees:** Partition $\mathbb{R}^p$ into $M$ regions $R_1, \dots, R_M$, predicting the region mean $\hat{c}_m = \frac{1}{|R_m|}\sum_{\mathbf{x}_i \in R_m} y_i$ to minimize Sum of Squared Errors $\sum_{i=1}^N (y_i - f(\mathbf{x}_i))^2$.
- **Classification Trees:** At node $m$ with $N_m$ observations and class proportions $\hat{p}_{mk} = \frac{1}{N_m}\sum_{\mathbf{x}_i \in R_m} I(y_i = k)$, greedily choose feature $j$ and split point $s$ to maximize impurity reduction:
  - **Gini Index:** $Q_m(T) = \sum_{k=1}^K \hat{p}_{mk}(1 - \hat{p}_{mk}) = 1 - \sum_{k=1}^K \hat{p}_{mk}^2$
  - **Cross-Entropy / Deviance:** $Q_m(T) = -\sum_{k=1}^K \hat{p}_{mk} \log \hat{p}_{mk}$
  *(Both are strictly concave, peaking at uniform $\hat{p}$ and hitting $0$ at pure leaves!)*

### 3.2 Boosting: AdaBoost & Gradient Boosting (Chapter 10)

- **AdaBoost.M1 (Exponential Loss $\sum_{i=1}^N e^{-y_i f(\mathbf{x}_i)}$):**
  1. Initialize sample weights $w_i = \frac{1}{N}$ ($\mathbf{w} \in \mathbb{R}^N$).
  2. Fit weak classifier $G_m(\mathbf{x}) \in \{-1, +1\}$ using weights $\mathbf{w}$.
  3. Compute weighted error:

$$
\text{err}_m = \frac{\sum_{i=1}^N w_i I(y_i \neq G_m(\mathbf{x}_i))}{\sum_{i=1}^N w_i}
$$

  4. Compute tree weight $\alpha_m = \log\!\left(\frac{1 - \text{err}_m}{\text{err}_m}\right)$ *(Note: $\frac{1}{2}\ln(\dots)$ in Freund–Schapire form; ESL uses $\alpha_m = \ln\frac{1-\text{err}_m}{\text{err}_m}$ with $w_i \leftarrow w_i \exp\big(\alpha_m I(y_i \neq G_m(\mathbf{x}_i))\big)$)*.
  5. Update weights (amplifying misclassified points) and output $G(\mathbf{x}) = \operatorname{sign}\!\left(\sum_{m=1}^M \alpha_m G_m(\mathbf{x})\right)$.

- **Gradient Boosting (GBM):** Generalizes AdaBoost to **any** differentiable loss $L(y, f(\mathbf{x}))$. At step $m$, compute the **pseudo-residuals** (negative gradient vector $\mathbf{r}_m \in \mathbb{R}^N$):

$$
r_{im} = -\left[\frac{\partial L(y_i, f(\mathbf{x}_i))}{\partial f(\mathbf{x}_i)}\right]_{f = f_{m-1}}
$$

  For squared error $L(y, f) = \frac{1}{2}(y - f)^2$, $r_{im} = y_i - f_{m-1}(\mathbf{x}_i)$—literally the residual! Fit a regression tree $h_m(\mathbf{x})$ to $\mathbf{r}_m$, solve optimal leaf values $\gamma_{jm}$, and update $f_m(\mathbf{x}) = f_{m-1}(\mathbf{x}) + \nu \sum_{j=1}^{J_m} \gamma_{jm} I(\mathbf{x} \in R_{jm})$ with shrinkage (learning rate) $\nu \in (0, 1]$.

### 3.3 Step-by-Step "Trivial" Details Explained

- **Why is AdaBoost literally Forward Stagewise Additive Modeling with Exponential Loss $L(y, f) = e^{-y f}$?**
  Adding $\beta G(\mathbf{x})$ to $f_{m-1}(\mathbf{x})$ gives objective $\sum_{i=1}^N w_i^{(m)} e^{-y_i \beta G(\mathbf{x}_i)}$, where $w_i^{(m)} = e^{-y_i f_{m-1}(\mathbf{x}_i)}$. Separating correct predictions ($y_i G = +1 \implies e^{-\beta}$) from wrong predictions ($y_i G = -1 \implies e^{+\beta}$) gives:

$$
(e^\beta - e^{-\beta}) \sum_{i=1}^N w_i^{(m)} I(y_i \neq G(\mathbf{x}_i)) + e^{-\beta} \sum_{i=1}^N w_i^{(m)}
$$

  Differentiating with respect to $\beta$ and setting to zero immediately yields $\beta^* = \frac{1}{2}\ln\!\left(\frac{1 - \text{err}_m}{\text{err}_m}\right)$!

---

## 4. Algorithms, Failure Modes & Edge Cases

### Gradient Boosting Algorithm (with Shrinkage & Subsampling)
1. Initialize $f_0(\mathbf{x}) = \arg\min_\gamma \sum_{i=1}^N L(y_i, \gamma)$.
2. For $m = 1, \dots, M$:
   - Compute pseudo-residuals $r_{im} = -\left.\frac{\partial L(y_i, f(\mathbf{x}_i))}{\partial f(\mathbf{x}_i)}\right|_{f=f_{m-1}}$.
   - Fit a $J$-leaf regression tree to $\{(\mathbf{x}_i, r_{im})\}_{i=1}^N$ (optionally on a random subsample of rows, *Stochastic Gradient Boosting*).
   - Update $f_m(\mathbf{x}) = f_{m-1}(\mathbf{x}) + \nu \sum_{j=1}^J \gamma_{jm} I(\mathbf{x} \in R_{jm})$.

### Failure Modes & Edge Cases
- **AdaBoost sensitivity to label noise / outliers:** Because exponential loss $e^{-y f}$ grows exponentially for large negative margins $y f \ll 0$, a single mislabeled outlier can dominate sample weights $\mathbf{w}$ and derail boosting. Use **deviance (log-loss)** or **Huber loss** in GBM for noisy data.
- **Overfitting with too many trees $M$ or large $\nu$:** Unlike Random Forests, Boosting *can* overfit if $M$ is too large. Always pair small learning rates ($\nu \le 0.1$) with early stopping on a validation set.
- **Weak learner worse than random ($\text{err}_m \ge 0.5$):** In AdaBoost, if $\text{err}_m \ge 0.5$, $\alpha_m \le 0$ and the loop must stop or flip the classifier's sign.

---

## 5. Lab & Companion Walkthrough

- **Python Lab ([ch09_10_boosting.py](ch09_10_boosting.py)):** Verifies CART Gini impurity reduction ($0.16333$) on a 5-point split and verifies one AdaBoost weight-update step, showing how a single misclassified point out of 5 is reweighted to $0.5$ total weight while the 4 correct points share the remaining $0.5$ ($0.125$ each).
- **Solved Numericals ([02-Solved-Numericals.md](02-Solved-Numericals.md)):**
  - *Type 1:* Computing parent/child Gini impurities and weighted information gain by hand.
  - *Type 2:* Executing one full AdaBoost weight-normalization and $\alpha_m$ update step.

---

## 6. Summary & Key Takeaways

- **CART** greedily partitions feature space using SSE (regression) or Gini / Cross-Entropy (classification).
- **AdaBoost** is forward stagewise additive modeling under exponential loss $e^{-y f}$, reweighting misclassified examples at each step.
- **Gradient Boosting (GBM)** generalizes boosting to any differentiable loss by fitting shallow trees to negative gradients (pseudo-residuals), regularized by shrinkage $\nu$ and early stopping.

---

← [Previous: Ch 7–8 — Model Selection & EM](../Ch07-08-Model-Selection-Bootstrap-and-EM/01-Chapter-Notes.md) | [Module Index](../README.md) | [Next: Ch 11–12 — Neural Nets & SVMs →](../Ch11-12-Neural-Nets-and-SVMs/01-Chapter-Notes.md)
