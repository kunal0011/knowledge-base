# Chapter 10: Inequalities and Limit Theorems

> **Reference:** Blitzstein & Hwang, *Introduction to Probability*, Ch. 10  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch10_limits.py](ch10_limits.py)

---

## 10.1 Concentration Inequalities (Bounding Tails Without Knowing the Distribution)

| Inequality | Requires | Bound | Intuition |
| :--- | :--- | :---: | :--- |
| **Markov** | $X \ge 0$ | $P(X \ge a) \le \frac{\mathbb{E}[X]}{a}$ | If average income is $\$50$k, at most $1/5$ can earn $\ge \$250$k! |
| **Chebyshev** | Finite $\mu, \sigma^2$ | $P(|X - \mu| \ge c) \le \frac{\sigma^2}{c^2}$ | Apply Markov to $(X - \mu)^2 \ge 0$! |
| **Chernoff** | Finite MGF $M_X(t)$ | $P(X \ge a) \le \min_{t > 0} e^{-ta} M_X(t)$ | Apply Markov to $e^{tX} \ge 0$ — gives **exponential** decay! |
| **Jensen** | Convex $g$ | $\mathbb{E}[g(X)] \ge g(\mathbb{E}[X])$ | Average of curve lies above curve of average (e.g., $\mathbb{E}[X^2] \ge (\mathbb{E}[X])^2$). |

---

## 10.2 Law of Large Numbers (LLN)

For i.i.d. $X_1, \dots, X_n$ with mean $\mu$ and finite variance $\sigma^2$, define the **sample mean** $\bar{X}_n = \frac{1}{n}\sum_{i=1}^n X_i$.
Notice $\mathbb{E}[\bar{X}_n] = \mu$ and $\operatorname{Var}(\bar{X}_n) = \frac{\sigma^2}{n} \to 0$!
- **Weak LLN:** For every $\epsilon > 0$, $P(|\bar{X}_n - \mu| > \epsilon) \le \frac{\sigma^2}{n \epsilon^2} \to 0$ as $n \to \infty$ (proved in 1 line by Chebyshev!).
- **Strong LLN:** $\bar{X}_n \to \mu$ **with probability 1** (almost surely).

---

## 10.3 Central Limit Theorem (CLT)

### Beginner's Intuition: Why Does the Bell Curve Appear Everywhere?
LLN says $\bar{X}_n \to \mu$, so if you don't zoom in, the distribution collapses to a spike at $\mu$.
Zoom in by $\sqrt{n}$ (since $\operatorname{SD}(\bar{X}_n) = \frac{\sigma}{\sqrt{n}}$):

$$
\frac{\bar{X}_n - \mu}{\sigma / \sqrt{n}} = \frac{\sum_{i=1}^n X_i - n\mu}{\sigma\sqrt{n}} \xrightarrow{d} \mathcal{N}(0, 1) \quad \text{as } n \to \infty
$$

**No matter what distribution $X_i$ starts with** (coin flips, dice, Exponential, Uniform — as long as $\sigma^2 < \infty$), the sum of many independent copies converges to a **Normal**! *(Exception: heavy-tailed Cauchy has infinite mean/variance and violates CLT!)*

---

## 10.4 Step-by-Step "Trivial" Details Explained

- **Line-by-line proof of Chebyshev from Markov:**
  Let $Y = (X - \mu)^2$. Since squares are always $\ge 0$, $Y \ge 0$ satisfies Markov's requirement! Also, $|X - \mu| \ge c \iff (X - \mu)^2 \ge c^2$. Apply Markov to $Y$ at threshold $c^2$:

$$
P(|X - \mu| \ge c) = P((X - \mu)^2 \ge c^2) \le \frac{\mathbb{E}[(X - \mu)^2]}{c^2} = \frac{\sigma^2}{c^2}
$$

- **Why is $\operatorname{Var}(\bar{X}_n) = \frac{\sigma^2}{n}$ (and NOT $\frac{\sigma^2}{n^2}$)?**
  Because $\bar{X}_n = \frac{1}{n}(X_1 + \dots + X_n)$. Pulling out the constant $\frac{1}{n}$ **squares** it to $\frac{1}{n^2}$, while summing $n$ independent variances gives $n \sigma^2$:

$$
\operatorname{Var}(\bar{X}_n) = \frac{1}{n^2} \sum_{i=1}^n \operatorname{Var}(X_i) = \frac{n \sigma^2}{n^2} = \frac{\sigma^2}{n}
$$

  Taking the square root gives $\operatorname{SD}(\bar{X}_n) = \frac{\sigma}{\sqrt{n}}$ — which is why cutting error in half requires **$4\times$ as many samples**!
