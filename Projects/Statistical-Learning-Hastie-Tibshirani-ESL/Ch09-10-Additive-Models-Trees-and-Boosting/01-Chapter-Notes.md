# Chapters 9–10: Additive Models, CART Trees & Boosting

> **Reference:** Hastie, Tibshirani, Friedman, *ESL*, Ch. 9–10  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch09_10_boosting.py](ch09_10_boosting.py)

---

## 1. CART Decision Trees & Impurity Measures (Chapter 9)

- **Regression Trees:** Split region to minimize Sum of Squared Errors (predict leaf mean).
- **Classification Trees:** At node $m$ with class proportions $\hat{p}_{mk}$, greedily split to reduce impurity:
  - **Gini Index:** $\sum_{k=1}^K \hat{p}_{mk}(1 - \hat{p}_{mk}) = 1 - \sum \hat{p}_{mk}^2$.
  - **Cross-Entropy / Deviance:** $-\sum_{k=1}^K \hat{p}_{mk} \log \hat{p}_{mk}$.
  *(Both are strictly concave, peaking at uniform $\hat{p}$ and hitting $0$ at pure leaves!)*

---

## 2. Boosting: AdaBoost & Gradient Boosting (Chapter 10)

### Beginner's Intuition: Turning Weak Learners into a Strong Committee
Instead of training deep independent trees (Bagging), **Boosting** trains shallow trees **sequentially**, where each new tree fixes the mistakes of the previous ones!
- **AdaBoost.M1 (Exponential Loss $\sum e^{-y_i f(x_i)}$):**
  1. Fit weak classifier $G_m(x) \in \{-1, +1\}$ using sample weights $w_i$.
  2. Weighted error $\text{err}_m = \frac{\sum w_i I(y_i \neq G_m(x_i))}{\sum w_i}$.
  3. Tree weight $\alpha_m = \log\!\left(\frac{1 - \text{err}_m}{\text{err}_m}\right)$ *(Note: $1/2 \ln(\dots)$ in Freund-Schapire form; ESL uses $\alpha_m = \ln\frac{1-\text{err}_m}{\text{err}_m}$ with $w_i \leftarrow w_i \exp(\alpha_m I(y_i \neq G_m(x_i)))$).*
  4. Increase weights on misclassified points!
- **Gradient Boosting (GBM):** Generalizes AdaBoost to **any** differentiable loss $L(y, f(x))$: fit each new tree $h_m(x)$ to the **pseudo-residuals** (negative gradient) $r_{im} = -\left[\frac{\partial L(y_i, f(x_i))}{\partial f(x_i)}\right]_{f = f_{m-1}}$ (which for squared error $\frac{1}{2}(y - f)^2$ is literally $y_i - f_{m-1}(x_i)$)!

---

## 3. Step-by-Step "Trivial" Details Explained

- **Why is AdaBoost literally Forward Stagewise Additive Modeling with Exponential Loss $L(y, f) = e^{-y f}$?**
  Adding $\beta G(x)$ gives $\sum w_i^{(m)} e^{-y_i \beta G(x_i)}$, where $w_i^{(m)} = e^{-y_i f_{m-1}(x_i)}$! Separating correct ($y_i G = +1 \to e^{-\beta}$) from wrong ($y_i G = -1 \to e^{+\beta}$) and minimizing over $\beta$ immediately gives $\beta^* = \frac{1}{2}\ln\frac{1 - \text{err}_m}{\text{err}_m}$!
