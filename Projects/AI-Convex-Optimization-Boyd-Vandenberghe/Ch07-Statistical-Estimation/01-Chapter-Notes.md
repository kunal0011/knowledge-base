# Chapter 7: Statistical Estimation

> **Reference:** Boyd & Vandenberghe, *Convex Optimization*, Ch. 7  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch07_estimation.py](ch07_estimation.py)

---

## 7.1 Maximum Likelihood Estimation as Convex Optimization

When $p(x; \theta)$ is **log-concave** in $\theta$ (e.g. Exponential families!), maximizing $\ell(\theta) = \sum_{i=1}^n \log p(x_i; \theta)$ is equivalent to **minimizing a convex negative log-likelihood** $-\ell(\theta)$!

### Logistic Regression (Convex Binary Classification)
Model $P(y = 1 \mid x) = \frac{1}{1 + e^{-(w^\top x + b)}}$ ($y_i \in \{0, 1\}$). Negative log-likelihood:

$$
-\ell(w, b) = \sum_{i=1}^n \Big[ \log(1 + e^{w^\top x_i + b}) - y_i(w^\top x_i + b) \Big]
$$

Because `log(1 + exp(z))` is convex in $z$ and $w^\top x_i + b$ is affine, Logistic Regression is **strictly convex** (when regularized) with a unique global optimum!

---

## 7.2 Maximum Entropy & Exponential Families

### Beginner's Intuition: Least Biased Distribution Matching Constraints
Suppose you know $\mathbb{E}[x] = \mu$ (and maybe $\mathbb{E}[x^2] = s$), and nothing else. Which probability distribution $p$ should you pick?
**Maximum Entropy Principle:** Maximize Shannon entropy $H(p) = -\sum_i p_i \log p_i$ (equivalent to minimizing convex $\sum p_i \log p_i$) subject to $p \succeq 0$, $\mathbf{1}^\top p = 1$, and moment constraints $\sum p_i f_k(x_i) = c_k$.
- **Result via Lagrange Duality:** The optimal distribution is **always** an Exponential Family $p_i^* \propto \exp(\sum_k \lambda_k f_k(x_i))$!

---

## 7.3 Step-by-Step "Trivial" Details Explained

- **Why is Logistic Regression convex even though the sigmoid $\sigma(z) = \frac{1}{1+e^{-z}}$ is NOT convex?**
  We do **not** minimize squared error $(y - \sigma(z))^2$ (which *is* non-convex!). We minimize $-\log \sigma(z) = \log(1 + e^{-z})$, whose second derivative is $\sigma(z)(1 - \sigma(z)) > 0$ everywhere!
