# Chapter 12: Linear Algebra in Probability & Statistics

> **Reference:** Gilbert Strang, *Introduction to Linear Algebra*, Ch. 12 (Sections 12.1–12.3)  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch12_prob_stats.py](ch12_prob_stats.py)

---

## 12.1 Mean, Variance, and Probability

### Beginner's Intuition: Probabilities as Dot Products
If a random variable $X$ takes values $x = [x_1, \dots, x_n]^\top$ with probabilities $p = [p_1, \dots, p_n]^\top$ ($\sum p_i = 1$), then:
- **Mean:** $m = \mathbb{E}[X] = \sum p_i x_i = p^\top x$ (literally a dot product!).
- **Variance:** $\sigma^2 = \mathbb{E}[(X - m)^2] = \sum p_i (x_i - m)^2$ (weighted squared distance from the mean).
- **Sample Covariance Matrix:** Given $n$ data vectors in $\mathbb{R}^d$, first subtract the mean $\bar{x}$ from every column to form centered matrix $A_0 \in \mathbb{R}^{d \times n}$. Then:

$$
S = \frac{1}{n - 1} A_0 A_0^\top
$$

*(Why divide by $n - 1$ instead of $n$? Because subtracting $\bar{x}$ forces the $n$ centered columns to sum to $0$, leaving only $n - 1$ independent degrees of freedom!)*

---

## 12.2 Covariance Matrices and Joint Probabilities

When you measure $d$ variables at once ($X = [X_1, \dots, X_d]^\top$, like height and weight), a single variance isn't enough — you also need to know how pairs move together!

$$
\Sigma = \operatorname{Cov}(X) = \mathbb{E}[(X - \mu)(X - \mu)^\top]
$$

- **Diagonal $\Sigma_{ii}$:** Variance $\operatorname{Var}(X_i)$ of feature $i$.
- **Off-diagonal $\Sigma_{ij}$:** Covariance $\operatorname{Cov}(X_i, X_j)$ between features $i$ and $j$. Dividing by $\sigma_i \sigma_j$ gives the correlation $\rho_{ij} \in [-1, 1]$ (which is literally $\cos\theta$ between centered data vectors!).
- **Why $\Sigma$ is ALWAYS Positive Semidefinite:** Pick any weights $v \in \mathbb{R}^d$. Then $v^\top \Sigma v = \operatorname{Var}(v^\top X) \ge 0$!
- **Transforming Random Vectors ($Y = AX + b$):** Shifting by $b$ shifts the mean ($\mu_Y = A\mu + b$) without changing spread; multiplying by $A$ transforms covariance by **$\Sigma_Y = A \Sigma A^\top$**.

---

## 12.3 Multivariate Gaussian, Weighted Least Squares & Kalman Filter

### Multivariate Gaussian $\mathcal{N}(\mu, \Sigma)$

$$
p(x) = \frac{1}{(2\pi)^{d/2} \sqrt{\det(\Sigma)}} \exp\!\left( -\frac{1}{2} (x - \mu)^\top \Sigma^{-1} (x - \mu) \right)
$$

Notice the exponent contains $(x - \mu)^\top \Sigma^{-1} (x - \mu)$ — a **positive definite quadratic form** (Ch. 6)! Its level sets are **ellipsoids** aligned with the eigenvectors of $\Sigma$.

### Weighted Least Squares (Trusting Better Sensors More)
In Chapter 4, ordinary Least Squares treated every measurement equally. What if Sensor 1 is very accurate ($\sigma_1^2 = 1$) and Sensor 2 is noisy ($\sigma_2^2 = 4$)?
Divide each row by $\sigma_i$ (i.e., weight by $W = \Sigma^{-1}$):

$$
(A^\top \Sigma^{-1} A) \hat{x}_W = A^\top \Sigma^{-1} b
$$

By the **Gauss-Markov Theorem**, $\hat{x}_W$ has the **smallest possible variance** among all linear unbiased estimators (**BLUE**), with covariance $\operatorname{Cov}(\hat{x}_W) = (A^\top \Sigma^{-1} A)^{-1}$.

### Recursive Least Squares & The Kalman Filter
What if new sensor measurements arrive **one at a time** in real time (like GPS tracking a rocket)? You don't want to re-invert $(A^\top W A)$ from scratch at every millisecond!
The **Kalman Filter** updates your previous estimate $(\hat{x}, P)$ using the **Kalman Gain $K$** (which balances prior uncertainty $P$ against new sensor noise $\Sigma_{\text{new}}$):
- **Kalman Gain:** $K = P A_{\text{new}}^\top (A_{\text{new}} P A_{\text{new}}^\top + \Sigma_{\text{new}})^{-1}$
- **Updated Estimate:** $\hat{x}_{\text{new}} = \hat{x} + K (b_{\text{new}} - A_{\text{new}} \hat{x})$ *(old guess + gain $\times$ surprise!)*
- **Updated Uncertainty:** $P_{\text{new}} = (I - K A_{\text{new}}) P$
