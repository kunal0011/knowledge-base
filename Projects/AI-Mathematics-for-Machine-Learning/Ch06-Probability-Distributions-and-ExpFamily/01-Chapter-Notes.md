# Chapter 6: Probability, Distributions, and Exponential Families

> **Reference:** Deisenroth, Faisal, Ong — *Mathematics for Machine Learning*, Ch. 6  
> **Companion Lab:** [ch06_probability.py](ch06_probability.py) | **Quiz:** [02-Quiz-and-Solutions.md](02-Quiz-and-Solutions.md)

---

## 1. Probability Spaces, Sum/Product Rules & Bayes' Theorem

A probability space $(\Omega, \mathcal{A}, P)$ maps measurable events to $[0, 1]$ with $P(\Omega) = 1$ and countable additivity. In ML, we work with random variables $X : \Omega \to \mathcal{T}$ and their PMFs/PDFs.

### The Two Fundamental Rules
1. **Sum Rule (Marginalization):**

$$
p(x) = \sum_{y} p(x, y) \quad (\text{discrete}), \qquad p(x) = \int p(x, y) \, dy \quad (\text{continuous})
$$

2. **Product Rule:**

$$
p(x, y) = p(y \mid x) \, p(x) = p(x \mid y) \, p(y)
$$

### Bayes' Theorem

$$
p(x \mid y) = \frac{p(y \mid x) \, p(x)}{p(y)} = \frac{p(y \mid x) \, p(x)}{\int p(y \mid x') \, p(x') \, dx'}
$$

- **Prior:** $p(x)$ | **Likelihood:** $p(y \mid x)$ | **Evidence / Marginal Likelihood:** $p(y)$ | **Posterior:** $p(x \mid y)$.

---

## 2. Summary Statistics, Covariance & Independence

- **Expectation:** $\mathbb{E}_X[g(x)] = \int g(x) p(x) \, dx$ (linear: $\mathbb{E}[AX + b] = A\mathbb{E}[X] + b$).
- **Covariance Matrix:** $\operatorname{Cov}[X] = \mathbb{E}[(X - \mu)(X - \mu)^\top] = \mathbb{E}[X X^\top] - \mu\mu^\top \succeq 0$.
- **Affine Covariance Transform:** $\operatorname{Cov}[AX + b] = A \operatorname{Cov}[X] A^\top$.
- **Law of Total Variance (EVE's Law):**

$$
\operatorname{Var}[Y] = \mathbb{E}_X[\operatorname{Var}[Y \mid X]] + \operatorname{Var}_X[\mathbb{E}[Y \mid X]]
$$

---

## 3. The Multivariate Gaussian Distribution

A random vector $x \in \mathbb{R}^D$ follows $\mathcal{N}(\mu, \Sigma)$ ($\Sigma \succ 0$) if:

$$
p(x \mid \mu, \Sigma) = (2\pi)^{-D/2} |\Sigma|^{-1/2} \exp\!\left( -\frac{1}{2} (x - \mu)^\top \Sigma^{-1} (x - \mu) \right)
$$

### Marginals and Conditionals (Exact Closed Form)
Partition $x = \begin{bmatrix} x_A \\ x_B \end{bmatrix}$ with $\mu = \begin{bmatrix} \mu_A \\ \mu_B \end{bmatrix}$ and $\Sigma = \begin{bmatrix} \Sigma_{AA} & \Sigma_{AB} \\ \Sigma_{BA} & \Sigma_{BB} \end{bmatrix}$:

1. **Marginal:** $p(x_A) = \mathcal{N}(x_A \mid \mu_A, \Sigma_{AA})$ (simply slice $\mu, \Sigma$!).
2. **Conditional:** $p(x_A \mid x_B) = \mathcal{N}(x_A \mid \mu_{A|B}, \Sigma_{A|B})$ where:

$$
\mu_{A|B} = \mu_A + \Sigma_{AB} \Sigma_{BB}^{-1} (x_B - \mu_B), \qquad \Sigma_{A|B} = \Sigma_{AA} - \Sigma_{AB} \Sigma_{BB}^{-1} \Sigma_{BA}
$$

Notice that $\Sigma_{A|B}$ is the **Schur complement** of $\Sigma_{BB}$ in $\Sigma$, and conditioning **never increases** variance!

### Product of Two Gaussians
The product of two Gaussian PDFs is proportional to a Gaussian:

$$
\mathcal{N}(x \mid a, A) \, \mathcal{N}(x \mid b, B) \propto \mathcal{N}(x \mid c, C), \quad C = (A^{-1} + B^{-1})^{-1}, \quad c = C(A^{-1} a + B^{-1} b)
$$

### Worked Numerical 1: Gaussian Conditioning
Let $(X_1, X_2)^\top \sim \mathcal{N}\!\left(\begin{bmatrix} 1 \\ 2 \end{bmatrix}, \begin{bmatrix} 4 & 2 \\ 2 & 4 \end{bmatrix}\right)$. Find $p(X_1 \mid X_2 = 4)$.

**Solution:**
- $\mu_{1|2} = 1 + 2 \cdot 4^{-1} \cdot (4 - 2) = 1 + 1 = 2$.
- $\Sigma_{1|2} = 4 - 2 \cdot 4^{-1} \cdot 2 = 4 - 1 = 3$.
- Thus $X_1 \mid (X_2 = 4) \sim \mathcal{N}(2, 3)$.

---

## 4. Conjugacy & the Exponential Family

### Exponential Family Form
A distribution belongs to the **exponential family** if its density takes the canonical form:

$$
p(x \mid \theta) = h(x) \exp\!\left( \langle \theta, \phi(x) \rangle - A(\theta) \right)
$$

where $\theta$ are **natural parameters**, $\phi(x)$ are **sufficient statistics**, $h(x)$ is the base measure, and $A(\theta) = \log \int h(x) \exp(\langle \theta, \phi(x) \rangle) \, dx$ is the **log-partition function**.

**Crucial cumulant property of $A(\theta)$:**

$$
\nabla_\theta A(\theta) = \mathbb{E}_{p}[\phi(x)], \qquad \nabla_\theta^2 A(\theta) = \operatorname{Cov}_p[\phi(x)] \succeq 0
$$

Hence $A(\theta)$ is always convex in $\theta$!

### Conjugate Priors
A prior $p(\theta)$ is **conjugate** to likelihood $p(x \mid \theta)$ if the posterior $p(\theta \mid x)$ has the same functional form as $p(\theta)$:
- **Beta-Binomial:** $\operatorname{Beta}(\alpha, \beta)$ + $k$ successes in $n$ trials $\implies \operatorname{Beta}(\alpha + k, \beta + n - k)$
- **Dirichlet-Categorical:** $\operatorname{Dir}(\alpha)$ + counts $c \implies \operatorname{Dir}(\alpha + c)$
- **Gaussian-Gaussian (known variance):** $\mathcal{N}(\mu_0, \sigma_0^2)$ + $N$ obs $\implies$ precision-weighted posterior mean.

---

## 5. Change of Variables

If $X$ has PDF $p_X(x)$ and $Y = U(X)$ is a diffeomorphism ($U$ invertible and differentiable with inverse $X = U^{-1}(Y)$), then by conservation of probability mass $|p_Y(y) \, dy| = |p_X(x) \, dx|$:

$$
p_Y(y) = p_X(U^{-1}(y)) \left| \det \frac{\partial U^{-1}(y)}{\partial y} \right| = p_X(x) \left| \det J_U(x) \right|^{-1}
$$

### Worked Numerical 2: Log-Normal Density via Change of Variables
Let $X \sim \mathcal{N}(\mu, \sigma^2)$ and $Y = e^X$ ($y > 0$). Then $U^{-1}(y) = \ln y$ and $\frac{d}{dy}(\ln y) = \frac{1}{y}$:

$$
p_Y(y) = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\!\left(-\frac{(\ln y - \mu)^2}{2\sigma^2}\right) \cdot \frac{1}{y}, \quad y > 0
$$

---

## 6. Connections to Production ML & Deep Learning

| Concept | Production ML / DL Application |
| :--- | :--- |
| **Change of Variables** | **Normalizing Flows & Continuous-Time Diffusion (ODEs):** Exact likelihood $\log p_Y(y) = \log p_X(z) - \log|\det J_U(z)|$. |
| **Gaussian Conditioning** | **Gaussian Process Regression & Diffusion Reverse Step:** $p(x_{t-1} \mid x_t, x_0)$ in DDPMs is an exact Gaussian conditional! |
| **Exponential Family & $\nabla A(\theta)$** | **GLMs, Softmax/Cross-Entropy & KL Divergence:** Softmax is the canonical link of the Categorical exponential family; $\nabla A(\theta)$ gives expected sufficient statistics. |
| **Reparameterization $x = \mu + L\epsilon$** | **VAEs & Variational Inference:** Moves stochasticity into $\epsilon \sim \mathcal{N}(0, I)$ so gradients flow cleanly through $\mu, L$. |
