# Chapter 6: Quiz and Full Solutions

---

## Questions

1. **Bayes' Theorem (Medical / Rare Event):** A rare defect occurs in $0.5\%$ of chips. A test has $98\%$ sensitivity ($P(+ \mid D) = 0.98$) and $95\%$ specificity ($P(- \mid \neg D) = 0.95$). If a chip tests positive, what is $P(D \mid +)$?
2. **Gaussian Conditional & Independence:** Suppose $(X_1, X_2)^\top \sim \mathcal{N}(\mu, \Sigma)$ with $\Sigma = \begin{bmatrix} 2 & -1 \\ -1 & 2 \end{bmatrix}$ and $\mu = [0, 0]^\top$. Find $p(X_1 \mid X_2 = 2)$ and explain why uncorrelatedness implies independence for jointly Gaussian variables.
3. **Exponential Family Canonical Form:** Write the Bernoulli distribution $p(x \mid \mu) = \mu^x (1 - \mu)^{1-x}$ ($x \in \{0, 1\}$) in exponential family form $h(x)\exp(\theta x - A(\theta))$, and verify $A'(\theta) = \mu$ and $A''(\theta) = \mu(1 - \mu)$.
4. **Change of Variables in 2D:** Let $(X_1, X_2) \sim \mathcal{N}(0, I_2)$ and define polar-like transformation $Y_1 = X_1 + X_2$, $Y_2 = X_1 - X_2$. Find the joint PDF $p_Y(y_1, y_2)$.
5. **Sum of Independent Gaussians:** If $X \sim \mathcal{N}(\mu_1, \Sigma_1)$ and $Y \sim \mathcal{N}(\mu_2, \Sigma_2)$ are independent, what is the distribution of $Z = A X + B Y + c$?
6. **Conjugate Beta-Binomial Update:** Starting from a uniform prior $\mu \sim \operatorname{Beta}(1, 1)$, you observe $7$ heads in $10$ coin flips. Compute the posterior distribution and posterior mean $\mathbb{E}[\mu \mid \text{data}]$.

---

## Full Solutions

### 1. Bayes' Theorem
$P(D) = 0.005$, $P(\neg D) = 0.995$, $P(+ \mid \neg D) = 1 - 0.95 = 0.05$.

$$
P(D \mid +) = \frac{0.98 \times 0.005}{0.98 \times 0.005 + 0.05 \times 0.995} = \frac{0.0049}{0.0049 + 0.04975} = \frac{0.0049}{0.05465} \approx 0.0897 \; (8.97\%)
$$

### 2. Gaussian Conditional & Independence
- $\mu_{1|2} = 0 + (-1) \cdot \frac{1}{2} \cdot (2 - 0) = -1$.
- $\Sigma_{1|2} = 2 - (-1) \cdot \frac{1}{2} \cdot (-1) = 1.5$.
- So $X_1 \mid (X_2 = 2) \sim \mathcal{N}(-1, 1.5)$.
- When $\Sigma_{12} = 0$, $\Sigma$ is diagonal, so $\Sigma^{-1}$ is diagonal and the quadratic form splits additively: $p(x_1, x_2) = p(x_1)p(x_2)$, proving independence.

### 3. Exponential Family Canonical Form
$$
p(x \mid \mu) = (1-\mu) \exp\!\left( x \ln\frac{\mu}{1-\mu} \right) = \exp\!\left( \theta x - \ln(1 + e^\theta) \right)
$$

where $\theta = \ln\frac{\mu}{1-\mu}$ (logit), $h(x) = 1$, $\phi(x) = x$, and $A(\theta) = \ln(1 + e^\theta)$.
Differentiating:
- $A'(\theta) = \frac{e^\theta}{1 + e^\theta} = \sigma(\theta) = \mu = \mathbb{E}[X]$.
- $A''(\theta) = \sigma(\theta)(1 - \sigma(\theta)) = \mu(1 - \mu) = \operatorname{Var}(X)$.

### 4. Change of Variables in 2D
Here $Y = M X$ with $M = \begin{bmatrix} 1 & 1 \\ 1 & -1 \end{bmatrix}$, $|\det M| = |-2| = 2$, and $X = M^{-1} Y = \frac{1}{2} \begin{bmatrix} y_1 + y_2 \\ y_1 - y_2 \end{bmatrix}$.
Since $p_X(x) = \frac{1}{2\pi} e^{-\frac{1}{2}(x_1^2 + x_2^2)}$ and $x_1^2 + x_2^2 = \frac{1}{2}(y_1^2 + y_2^2)$:

$$
p_Y(y_1, y_2) = p_X(M^{-1} y) \cdot \frac{1}{|\det M|} = \frac{1}{4\pi} \exp\!\left(-\frac{y_1^2 + y_2^2}{4}\right) = \mathcal{N}(y_1 \mid 0, 2) \, \mathcal{N}(y_2 \mid 0, 2)
$$

### 5. Sum of Independent Gaussians
By linearity of expectation and independence ($\operatorname{Cov}(X, Y) = 0$):

$$
Z \sim \mathcal{N}(A\mu_1 + B\mu_2 + c, \; A\Sigma_1 A^\top + B\Sigma_2 B^\top)
$$

### 6. Conjugate Beta-Binomial Update
Posterior is $\operatorname{Beta}(1 + 7, 1 + 3) = \operatorname{Beta}(8, 4)$.
Posterior mean: $\mathbb{E}[\mu \mid \text{data}] = \frac{8}{8 + 4} = \frac{2}{3} \approx 0.6667$ (Laplace smoothing!).
