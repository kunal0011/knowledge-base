# Chapter 9: Parametric Inference, MLE & Fisher Information

> **Reference:** Wasserman, *All of Statistics*, Ch. 9  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch09_mle_fisher.py](ch09_mle_fisher.py)

---

## 9.1 Method of Moments vs. Maximum Likelihood Estimation (MLE)

1. **Method of Moments (MoM):** Set sample moments ($\frac{1}{n}\sum X_i^k$) equal to theoretical moments ($\mathbb{E}_\theta[X^k]$) and solve for $\theta$. Simple, consistent, but not always optimal!
2. **Maximum Likelihood Estimation (MLE):** Given i.i.d. $X_1, \dots, X_n \sim f(x; \theta)$, choose the parameter $\hat{\theta}_n$ that makes the observed data **most probable**:

$$
\mathcal{L}_n(\theta) = \prod_{i=1}^n f(X_i; \theta), \qquad \ell_n(\theta) = \log \mathcal{L}_n(\theta) = \sum_{i=1}^n \log f(X_i; \theta)
$$

*Equivariance of MLE:* If $\hat{\theta}$ is the MLE of $\theta$, then $g(\hat{\theta})$ is automatically the MLE of $g(\theta)$!

---

## 9.2 Fisher Information & The Cramér–Rao Lower Bound

### Beginner's Intuition: Curvature = Precision!
Suppose the log-likelihood curve $\ell(\theta)$ has a **sharp, narrow peak** around $\hat{\theta}$ (huge negative second derivative $-\ell''(\theta)$). Then moving $\theta$ slightly away from $\hat{\theta}$ drops the likelihood drastically — meaning the data pins down $\theta$ with **high precision**!
Conversely, a **flat peak** means lots of uncertainty!

Define the **Score** $s(X; \theta) = \frac{\partial}{\partial \theta}\log f(X; \theta)$ (which has $\mathbb{E}_\theta[s] = 0$) and **Fisher Information**:

$$
I(\theta) = \operatorname{Var}_\theta(s(X; \theta)) = -\mathbb{E}_\theta\!\left[\frac{\partial^2}{\partial \theta^2}\log f(X; \theta)\right], \qquad I_n(\theta) = n I(\theta)
$$

### Cramér–Rao Lower Bound & Asymptotic Optimality of MLE
- **Cramér–Rao Bound:** For *any* unbiased estimator $\hat{\theta}_n$, $\operatorname{Var}(\hat{\theta}_n) \ge \frac{1}{n I(\theta)}$.
- **Asymptotic Normality of MLE:** Under mild regularity conditions, the MLE **achieves** the Cramér–Rao bound as $n \to \infty$:

$$
\sqrt{n}(\hat{\theta}_{\text{MLE}} - \theta) \xrightarrow{d} \mathcal{N}\!\left(0, \; \frac{1}{I(\theta)}\right) \implies \operatorname{se}(\hat{\theta}_{\text{MLE}}) \approx \frac{1}{\sqrt{n I(\hat{\theta})}}
$$

---

## 9.3 Step-by-Step "Trivial" Details Explained

- **Why do we maximize $\log \mathcal{L}_n(\theta)$ instead of $\mathcal{L}_n(\theta)$?**
  1. $\log$ is strictly increasing, so it has the **exact same** maximizer $\hat{\theta}_{\text{MLE}}$.
  2. Multiplying $1{,}000$ small probabilities like $0.01^{1000} = 10^{-2000}$ underflows to `0.0` in floating-point arithmetic, whereas summing $\log$s stays numerically stable!
  3. Derivatives of sums are trivial compared to derivatives of $n$-fold products.
- **Why is $\mathbb{E}_\theta[s(X; \theta)] = 0$ and $\operatorname{Var}_\theta(s) = -\mathbb{E}_\theta[\ell''(\theta)]$?**
  Start from $\int f(x; \theta) \, dx = 1$. Differentiate both sides w.r.t. $\theta$ (using $f' = f \cdot \frac{\partial}{\partial \theta}\log f$):

$$
0 = \frac{\partial}{\partial \theta} \int f(x; \theta)\,dx = \int \left(\frac{\partial}{\partial \theta}\log f(x; \theta)\right) f(x; \theta)\,dx = \mathbb{E}_\theta[s(X; \theta)]
$$

  Differentiating a second time gives $0 = \mathbb{E}[\ell''(\theta)] + \mathbb{E}[s^2] \implies \operatorname{Var}(s) = \mathbb{E}[s^2] = -\mathbb{E}[\ell''(\theta)]$!
