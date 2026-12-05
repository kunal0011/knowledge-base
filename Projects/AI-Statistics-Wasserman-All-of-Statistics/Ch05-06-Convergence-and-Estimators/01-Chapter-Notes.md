# Chapters 5–6: Convergence of Random Variables & Models / Estimators

> **Reference:** Wasserman, *All of Statistics*, Ch. 5–6  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch05_06_convergence.py](ch05_06_convergence.py)

---

## 1. Three Modes of Convergence (Chapter 5)

### Beginner's Intuition: How Can Random Sequences Converge?
Unlike ordinary numbers ($1/n \to 0$), random variables can converge in **different strengths**:
1. **Convergence in Probability ($X_n \xrightarrow{P} X$):** For every tolerance $\epsilon > 0$, $P(|X_n - X| > \epsilon) \to 0$. *(Means: the chance of being far from $X$ vanishes!)*
2. **Convergence in Quadratic Mean ($X_n \xrightarrow{L_2} X$):** $\mathbb{E}[(X_n - X)^2] \to 0$. *(Stronger! By Chebyshev, $L_2 \implies \xrightarrow{P}$.)*
3. **Convergence in Distribution ($X_n \xrightarrow{d} X$):** The CDFs converge $F_n(x) \to F(x)$ at all continuity points of $F$ (weakest — only the *shapes* match, like CLT!).

### Slutsky's Theorem & The Delta Method (Asymptotic Workhorses!)
- **Slutsky's Theorem:** If $X_n \xrightarrow{d} X$ and $Y_n \xrightarrow{P} c$ (a constant!), then $X_n + Y_n \xrightarrow{d} X + c$ and $X_n Y_n \xrightarrow{d} c X$. *(Lets us replace unknown $\sigma$ with $\hat{\sigma}_n$ in CLT!)*
- **The Delta Method:** Suppose $\sqrt{n}(Y_n - \mu) \xrightarrow{d} \mathcal{N}(0, \sigma^2)$ and $g$ is differentiable with $g'(\mu) \neq 0$. By first-order Taylor expansion $g(Y_n) \approx g(\mu) + g'(\mu)(Y_n - \mu)$:

$$
\sqrt{n}\big(g(Y_n) - g(\mu)\big) \xrightarrow{d} \mathcal{N}\!\big(0, \; [g'(\mu)]^2 \sigma^2\big)
$$

---

## 2. Parametric vs. Nonparametric Models & Bias–Variance Tradeoff (Chapter 6)

- **Parametric Model:** $\{f(x; \theta) : \theta \in \Theta \subseteq \mathbb{R}^d\}$ (finite-dimensional parameter $\theta$, e.g., Normal $\mathcal{N}(\mu, \sigma^2)$).
- **Nonparametric Model:** No finite-dimensional assumption (e.g., all smooth densities or all CDFs).
- **Point Estimator $\hat{\theta}_n$:**
  - **Bias:** $\operatorname{bias}(\hat{\theta}_n) = \mathbb{E}[\hat{\theta}_n] - \theta$.
  - **Standard Error:** $\operatorname{se}(\hat{\theta}_n) = \sqrt{\operatorname{Var}(\hat{\theta}_n)}$.
  - **Mean Squared Error (MSE) Decomposition:**

$$
\operatorname{MSE}(\hat{\theta}_n) = \mathbb{E}[(\hat{\theta}_n - \theta)^2] = \operatorname{bias}^2(\hat{\theta}_n) + \operatorname{Var}(\hat{\theta}_n)
$$

*Consistency:* $\hat{\theta}_n \xrightarrow{P} \theta$ holds automatically whenever $\operatorname{bias} \to 0$ and $\operatorname{Var} \to 0$!

---

## 3. Step-by-Step "Trivial" Details Explained

- **Counterexample separating $\xrightarrow{d}$ from $\xrightarrow{P}$:**
  Let $X \sim \mathcal{N}(0, 1)$, and set $X_n = -X$ for every $n$. Since $-X$ has the exact same $\mathcal{N}(0, 1)$ distribution as $X$, $X_n \xrightarrow{d} X$ trivially! Yet $|X_n - X| = |2X|$ never goes to $0$, so $X_n \not\xrightarrow{P} X$! *(Only when $X = c$ is a constant do $\xrightarrow{d}$ and $\xrightarrow{P}$ become equivalent!)*
- **Line-by-line proof of $\operatorname{MSE}(\hat{\theta}) = \operatorname{bias}^2(\hat{\theta}) + \operatorname{Var}(\hat{\theta})$:**
  Let $\bar{\theta} = \mathbb{E}[\hat{\theta}]$. Add and subtract $\bar{\theta}$ inside $(\hat{\theta} - \theta)^2$:

$$
\mathbb{E}[(\hat{\theta} - \bar{\theta} + \bar{\theta} - \theta)^2] = \mathbb{E}[(\hat{\theta} - \bar{\theta})^2] + (\bar{\theta} - \theta)^2 + 2(\bar{\theta} - \theta) \underbrace{\mathbb{E}[\hat{\theta} - \bar{\theta}]}_{= 0} = \operatorname{Var}(\hat{\theta}) + \operatorname{bias}^2(\hat{\theta})
$$
