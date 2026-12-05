# Chapter 4: Linear Classification (LDA, QDA & Logistic Regression)

> **Reference:** Hastie, Tibshirani, Friedman, *ESL*, Ch. 4  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch04_classification.py](ch04_classification.py)

---

## 4.1 Generative Classification: LDA vs. QDA

Model class-conditional densities $f_k(x) = \mathcal{N}(x \mid \mu_k, \Sigma_k)$ and priors $\pi_k$, then apply Bayes' Rule:
- **Linear Discriminant Analysis (LDA):** Assumes **shared covariance** $\Sigma_k = \Sigma$ across all $K$ classes. The quadratic term $x^\top \Sigma^{-1} x$ cancels in $\log \frac{P(G=k|X=x)}{P(G=l|X=x)}$, leaving a **linear** decision boundary:

$$
\delta_k(x) = x^\top \Sigma^{-1} \mu_k - \frac{1}{2} \mu_k^\top \Sigma^{-1} \mu_k + \log \pi_k
$$

- **Quadratic Discriminant Analysis (QDA):** Allows distinct $\Sigma_k$ per class $\implies$ **quadratic** decision boundary (more flexible, higher variance).

---

## 4.2 Discriminative Classification: Logistic Regression & IRLS

Models log-odds directly without assuming $X$ is Gaussian: $\log \frac{P(G=k \mid X=x)}{P(G=K \mid X=x)} = \beta_{k0} + \beta_k^\top x$.
Solved by Newton–Raphson, which takes the exact form of **Iteratively Reweighted Least Squares (IRLS)** with weight matrix $W = \operatorname{diag}(p_i(1 - p_i))$:

$$
\beta^{\text{new}} = (X^\top W X)^{-1} X^\top W z, \qquad z = X\beta^{\text{old}} + W^{-1}(y - p)
$$

- **LDA vs. Logistic:** LDA assumes Gaussian $X$ (more efficient if true); Logistic makes no assumption on $X$ (more robust to outliers).

---

## 4.3 Step-by-Step "Trivial" Details Explained

- **Why does $x^\top \Sigma^{-1} x$ cancel in LDA?**
  $\log f_k(x) = -\frac{1}{2} x^\top \Sigma^{-1} x + x^\top \Sigma^{-1} \mu_k - \frac{1}{2}\mu_k^\top \Sigma^{-1} \mu_k + \text{const}$. Since $-\frac{1}{2}x^\top \Sigma^{-1} x$ and the $\log|\Sigma|$ constant are **identical for every class $k$**, they drop out when comparing $\delta_k(x)$ vs. $\delta_l(x)$!
