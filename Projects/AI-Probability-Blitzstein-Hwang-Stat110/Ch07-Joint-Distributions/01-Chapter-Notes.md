# Chapter 7: Joint Distributions

> **Reference:** Blitzstein & Hwang, *Introduction to Probability*, Ch. 7  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch07_joint.py](ch07_joint.py)

---

## 7.1 Joint, Marginal & Conditional Distributions

### Beginner's Intuition: Studying Two RVs Together
A single RV's distribution tells you about $X$ alone, but **not** how $X$ and $Y$ interact (e.g., height and weight).
- **Joint PDF $f_{X, Y}(x, y)$:** Integrating over a 2D region $B \subseteq \mathbb{R}^2$ gives $P((X, Y) \in B) = \iint_B f_{X, Y}(x, y) \, dx \, dy$.
- **Marginal PDF (Collapse one variable out!):**

$$
f_X(x) = \int_{-\infty}^\infty f_{X, Y}(x, y) \, dy
$$

- **Conditional PDF (Slice at $X = x$ and re-normalize!):**

$$
f_{Y \mid X}(y \mid x) = \frac{f_{X, Y}(x, y)}{f_X(x)}
$$

- **Independence:** $X$ and $Y$ are independent iff $f_{X, Y}(x, y) = f_X(x) f_Y(y)$ (for discrete: $p_{X, Y}(x, y) = p_X(x) p_Y(y)$).
- **2D LOTUS:** $\mathbb{E}[g(X, Y)] = \iint g(x, y) f_{X, Y}(x, y) \, dx \, dy$.

---

## 7.2 Covariance & Correlation

How do we measure whether $X$ and $Y$ tend to move together?

$$
\operatorname{Cov}(X, Y) = \mathbb{E}[(X - \mathbb{E}[X])(Y - \mathbb{E}[Y])] = \mathbb{E}[XY] - \mathbb{E}[X]\mathbb{E}[Y]
$$

- **Variance of a Sum:** $\operatorname{Var}(X + Y) = \operatorname{Var}(X) + \operatorname{Var}(Y) + 2\operatorname{Cov}(X, Y)$.
- **Correlation (Scale-free $\in [-1, 1]$):**

$$
\operatorname{Corr}(X, Y) = \frac{\operatorname{Cov}(X, Y)}{\operatorname{SD}(X) \operatorname{SD}(Y)} \in [-1, 1]
$$

> **Crucial Warning:** Independent $\implies \operatorname{Cov}(X, Y) = 0$, **but $\operatorname{Cov}(X, Y) = 0$ does NOT imply independent!** (Example: $Z \sim \mathcal{N}(0, 1)$ and $W = Z^2$ have $\operatorname{Cov}(Z, Z^2) = \mathbb{E}[Z^3] = 0$, yet $W$ is completely determined by $Z$!)

---

## 7.3 Multinomial & Multivariate Normal (MVN)

- **Multinomial $\operatorname{Mult}_k(n, p)$:** Generalizes Binomial from 2 categories to $k$ categories:
  $P(X_1 = n_1, \dots, X_k = n_k) = \frac{n!}{n_1! \cdots n_k!} p_1^{n_1} \cdots p_k^{n_k}$, with $\operatorname{Cov}(X_i, X_j) = -n p_i p_j$ ($i \neq j$).
- **Multivariate Normal (MVN):** A random vector $X = (X_1, \dots, X_k)^\top$ is MVN iff **every linear combination** $t_1 X_1 + \dots + t_k X_k$ is Univariate Normal!
  - Special property of MVN: **Uncorrelated ($\operatorname{Cov}(X_i, X_j) = 0$) DOES imply independent!**

---

## 7.4 Step-by-Step "Trivial" Details Explained

- **Why do you integrate out $y$ to get the marginal $f_X(x)$?**
  For any narrow strip $x \in [a, b]$, $X$ is in $[a, b]$ regardless of what $Y$ is ($-\infty < Y < \infty$). So you must sum/integrate over **all** possible values of $y$: $\int_a^b \left(\int_{-\infty}^\infty f_{X,Y}(x, y)\,dy\right) dx$. The inner integral is literally $f_X(x)$!
- **Why does $\operatorname{Var}(X + Y)$ have $+2\operatorname{Cov}(X, Y)$?**
  Let $\mu_X = \mathbb{E}[X], \mu_Y = \mathbb{E}[Y]$. Then $(X + Y) - (\mu_X + \mu_Y) = (X - \mu_X) + (Y - \mu_Y)$. Square it and take $\mathbb{E}[\cdot]$:

$$
\mathbb{E}\big[((X - \mu_X) + (Y - \mu_Y))^2\big] = \mathbb{E}[(X - \mu_X)^2] + \mathbb{E}[(Y - \mu_Y)^2] + 2\mathbb{E}[(X - \mu_X)(Y - \mu_Y)]
$$

  which is $\operatorname{Var}(X) + \operatorname{Var}(Y) + 2\operatorname{Cov}(X, Y)$!
- **Why is Multinomial covariance $\operatorname{Cov}(X_i, X_j) = -n p_i p_j$ negative?**
  Because $X_1 + \dots + X_k = n$ is fixed! If category $i$ gets *more* counts, category $j$ must get *fewer* counts on average, so they move in opposite directions.
