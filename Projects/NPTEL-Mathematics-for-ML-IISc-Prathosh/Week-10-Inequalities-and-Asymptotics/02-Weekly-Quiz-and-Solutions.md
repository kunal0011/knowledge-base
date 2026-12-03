# Week 10: Weekly Quiz & Detailed Solutions

> **Topic:** Markov, Chebyshev, Hoeffding, LLN, CLT & PAC Sample Complexity  
> **Instructions:** Solve all 6 questions before expanding the solutions.

---

### Question 1
Which assumption is **strictly required** for **Markov's Inequality** $P(X \ge a) \le \frac{\mathbb{E}[X]}{a}$ ($a > 0$) to hold?
- (A) $X$ must be Gaussian.
- (B) $X$ must be non-negative ($X \ge 0$ almost surely).
- (C) $X$ must have finite variance.
- (D) $X$ must be bounded in $[0, 1]$.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
The proof uses $X \ge a \cdot \mathbb{I}\{X \ge a\}$, which fails if $X < 0$ when $X < a$. Thus $X \ge 0$ is required (finite variance is NOT needed, unlike Chebyshev!).

</details>

---

### Question 2 (Numerical)
Let $X_1, \dots, X_N \stackrel{\text{iid}}{\in} [0, 1]$. Using the **two-sided Hoeffding bound** $P(|\bar{X}_N - \mu| \ge \epsilon) \le 2 e^{-2 N \epsilon^2}$, how many samples $N$ are sufficient to guarantee $\epsilon = 0.1$ with failure probability $\delta = 2 e^{-4} \approx 0.0366$?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`200`**

**Step-by-Step Explanation:**
Set $2 e^{-2 N (0.1)^2} = 2 e^{-4}$:

$$
2 N (0.01) = 4 \implies 0.02 N = 4 \implies N = \frac{4}{0.02} = 200
$$

</details>

---

### Question 3 (Numerical)
A random variable $X$ has mean $\mu = 50$ and standard deviation $\sigma = 5$. Using **Chebyshev's Inequality**, what is the upper bound on $P(|X - 50| \ge 15)$?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`1/9` ($\approx 0.1111$)**

**Step-by-Step Explanation:**
By Chebyshev's inequality:

$$
P(|X - \mu| \ge \epsilon) \le \frac{\sigma^2}{\epsilon^2} = \frac{5^2}{15^2} = \frac{25}{225} = \frac{1}{9} \approx 0.1111
$$

</details>

---

### Question 4 (Numerical)
Let $X_1, \dots, X_{64}$ be i.i.d. random variables with mean $\mu = 5$ and variance $\sigma^2 = 16$. What is the **standard error** (standard deviation) of the sample mean $\bar{X}_{64} = \frac{1}{64}\sum_{i=1}^{64} X_i$?

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`0.5`**

**Step-by-Step Explanation:**

$$
\text{Var}(\bar{X}_{64}) = \frac{\sigma^2}{N} = \frac{16}{64} = 0.25 \implies \text{Std}(\bar{X}_{64}) = \sqrt{0.25} = 0.5
$$

</details>

---

### Question 5
In the **Union Bound + Hoeffding** argument for a finite hypothesis class $\mathcal{H}$ of size $|\mathcal{H}| = M$, how does the required sample size $N$ scale with $M$?
- (A) $O(M)$ (linear in $M$)
- (B) $O(M^2)$ (quadratic in $M$)
- (C) $O(\log M)$ (logarithmic in $M$)
- (D) $O(2^M)$ (exponential in $M$)

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(C)**

**Step-by-Step Explanation:**
By Union Bound over $M$ hypotheses, $P(\exists h \in \mathcal{H} : |\hat{R}(h) - R(h)| \ge \epsilon) \le M \cdot 2e^{-2N\epsilon^2} \le \delta$, which solves to $N \ge \frac{1}{2\epsilon^2}\ln\left(\frac{2M}{\delta}\right) = O\left(\frac{\log M + \log(1/\delta)}{\epsilon^2}\right)$.

</details>

---

### Question 6
What does the **Central Limit Theorem (CLT)** state about $\sqrt{N}(\bar{X}_N - \mu)$ as $N \to \infty$ (for i.i.d. $X_i$ with finite variance $\sigma^2$)?
- (A) It converges in probability to $0$.
- (B) It converges in distribution to $\mathcal{N}(0, \sigma^2)$.
- (C) It converges to a Uniform distribution.
- (D) It diverges to $\infty$.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
While $\bar{X}_N - \mu \to 0$ by the Law of Large Numbers, multiplying by $\sqrt{N}$ rescales the shrinking $O(1/\sqrt{N})$ fluctuations so that $\sqrt{N}(\bar{X}_N - \mu) \xrightarrow{d} \mathcal{N}(0, \sigma^2)$.

</details>
