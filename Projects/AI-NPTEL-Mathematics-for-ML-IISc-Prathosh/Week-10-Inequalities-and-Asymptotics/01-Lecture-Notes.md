# Week 10: Concentration Inequalities (Markov, Chebyshev, Hoeffding) and Asymptotic Theorems (LLN, CLT)

> **Course:** Mathematics for Machine Learning (IISc Bengaluru — Prof. A. P. Prathosh NPTEL Style)  
> **Prerequisites:** [Week 09: Probability & Gaussians](../Week-09-Probability-and-Gaussians/01-Lecture-Notes.md)  
> **Companion Lab:** [week10_concentration_pytorch.py](week10_concentration_pytorch.py)

---

## 1. Intuition & Motivation (101 Story)

How can a machine learning model trained on just $N = 10{,}000$ examples guarantee that its true error on **billions** of unseen test examples is within $\pm 2\%$? Or how can **Multi-Armed Bandits (UCB)** and **PAC Learning** bound the probability of a bad sample?

We don't know the true data distribution $P$, yet we can bound how far a sample average $\bar{X}_N = \frac{1}{N}\sum_{i=1}^N X_i$ can stray from its true mean $\mu = \mathbb{E}[X]$!
There is a **hierarchy of concentration inequalities**, each trading *more assumptions* for *exponentially tighter bounds*:
1. **Markov:** Only needs $X \ge 0$ and $\mathbb{E}[X]$ $\implies$ slow $O(1/t)$ tail decay.
2. **Chebyshev:** Adds $\text{Var}(X) = \sigma^2$ $\implies$ $O(1/(Nt^2))$ decay.
3. **Chernoff / Hoeffding:** Uses **all moments** via the Moment Generating Function (for bounded or sub-Gaussian $X_i$) $\implies$ **exponentially tight** $e^{-2 N t^2}$ decay!

---

## 2. Key Idea & Geometric Interpretation

### 2.1 The Chernoff Method: Exponentiating Before Applying Markov
Why does Markov give a loose $1/t$ bound while Hoeffding gives $e^{-2Nt^2}$?
For any $s > 0$, the event $\{X \ge a\}$ is **identical** to $\{e^{sX} \ge e^{sa}\}$ because $e^{sx}$ is strictly increasing! Applying Markov's inequality to the non-negative random variable $e^{sX}$ and optimizing over $s > 0$ turns polynomial tail decay into **exponential** tail decay!

### 2.2 Law of Large Numbers (LLN) vs. Central Limit Theorem (CLT)
- **LLN:** $\bar{X}_N \xrightarrow{P} \mu$ — tells us *where* the sample mean goes (converges to $\mu$).
- **CLT:** $\sqrt{N}(\bar{X}_N - \mu) \xrightarrow{d} \mathcal{N}(0, \sigma^2)$ — tells us the *shape and width* of fluctuations around $\mu$: error shrinks at rate $O(1/\sqrt{N})$ and becomes Gaussian **regardless** of the original distribution of $X_i$ (as long as $\sigma^2 < \infty$)!

---

## 3. Mathematical Formulation & Complete Derivations

### 3.1 Markov's Inequality (Complete Proof)
**Theorem:** For any non-negative random variable $X \ge 0$ and any $a > 0$:

$$
P(X \ge a) \le \frac{\mathbb{E}[X]}{a}
$$

**Proof:** Define the indicator $\mathbb{I}\{X \ge a\}$. Since $X \ge 0$:

$$
X \ge a \cdot \mathbb{I}\{X \ge a\} \quad \text{(check both cases: if } X \ge a, \; X \ge a\cdot 1; \text{ if } X < a, \; X \ge 0\text{)}
$$

Take expectations on both sides:

$$
\mathbb{E}[X] \ge a \, \mathbb{E}\big[\mathbb{I}\{X \ge a\}\big] = a \, P(X \ge a) \implies P(X \ge a) \le \frac{\mathbb{E}[X]}{a} \qquad \blacksquare
$$

### 3.2 Chebyshev's Inequality (Complete Proof)
**Theorem:** For any random variable $X$ with mean $\mu$ and finite variance $\sigma^2$, and any $\epsilon > 0$:

$$
P(|X - \mu| \ge \epsilon) \le \frac{\sigma^2}{\epsilon^2}
$$

**Proof:** Apply Markov's inequality to the non-negative variable $Y = (X - \mu)^2 \ge 0$ with threshold $a = \epsilon^2$:

$$
P(|X - \mu| \ge \epsilon) = P\big((X - \mu)^2 \ge \epsilon^2\big) \le \frac{\mathbb{E}[(X - \mu)^2]}{\epsilon^2} = \frac{\sigma^2}{\epsilon^2} \qquad \blacksquare
$$

For the sample mean $\bar{X}_N = \frac{1}{N}\sum_{i=1}^N X_i$ of i.i.d. variables, $\text{Var}(\bar{X}_N) = \frac{\sigma^2}{N}$, so $P(|\bar{X}_N - \mu| \ge \epsilon) \le \frac{\sigma^2}{N \epsilon^2} \to 0$ (**Weak Law of Large Numbers!**).

### 3.3 Hoeffding's Inequality & Sample Complexity
**Theorem (Hoeffding, 1963):** Let $X_1, \dots, X_N$ be independent random variables bounded in $[a_i, b_i]$. Let $\bar{X}_N = \frac{1}{N}\sum_{i=1}^N X_i$. Then for any $t > 0$:

$$
P\big(\bar{X}_N - \mathbb{E}[\bar{X}_N] \ge t\big) \le \exp\left(-\frac{2 N^2 t^2}{\sum_{i=1}^N (b_i - a_i)^2}\right)
$$

For i.i.d. $X_i \in [0, 1]$ (such as binary $0/1$ classification losses!), $b_i - a_i = 1$, giving the two-sided bound via union bound:

$$
P\big(|\bar{X}_N - \mu| \ge t\big) \le 2 \exp\big(-2 N t^2\big)
$$

**Proof Sketch (Hoeffding's Lemma):** Apply Chernoff bound $P(S_N - \mathbb{E}[S_N] \ge Nt) \le e^{-s N t} \prod_{i=1}^N \mathbb{E}[e^{s(X_i - \mu_i)}]$. Hoeffding's Lemma proves that for any zero-mean $Z \in [a, b]$, $\mathbb{E}[e^{sZ}] \le \exp\big(\frac{s^2(b - a)^2}{8}\big)$. Minimizing $e^{-sNt + \frac{s^2}{8}\sum (b_i-a_i)^2}$ over $s > 0$ gives $s^* = \frac{4Nt}{\sum (b_i - a_i)^2}$ and the exact exponent $-\frac{2N^2 t^2}{\sum (b_i-a_i)^2}$!

**PAC Sample Complexity Corollary:** Setting $2 e^{-2 N \epsilon^2} \le \delta$ and solving for $N$:

$$
N \ge \frac{1}{2\epsilon^2}\ln\left(\frac{2}{\delta}\right)
$$

Notice how $N$ scales only **logarithmically** in $1/\delta$ (confidence $99.9\%$ vs. $99\%$ barely costs any extra samples!), whereas Chebyshev would require $O(1/\delta)$ samples!

---

## 4. Research Context & Landmark References

| Reference | Authors / Year | Relevance to ML |
| :--- | :--- | :--- |
| **Probability Inequalities for Sums of Bounded RVs** | Wassily Hoeffding (1963) | Foundation of PAC learning, UCB bandits, and generalization bounds. |
| **High-Dimensional Probability** | Roman Vershynin (2018) | Modern sub-Gaussian, sub-exponential, and matrix concentration tools for ML theory. |

---

## 5. Worked Numericals

### Numerical 1: Chebyshev vs. Hoeffding Sample Size
Suppose $X_i \stackrel{\text{iid}}{\sim} \text{Bernoulli}(p)$ ($X_i \in [0, 1]$, worst-case variance $\sigma^2 \le 0.25$). How many samples $N$ guarantee $P(|\bar{X}_N - p| \ge 0.05) \le 0.02$ using:
1. **Chebyshev's Inequality:** $\frac{\sigma^2}{N \epsilon^2} \le 0.02 \implies N \ge \frac{0.25}{0.02 \times (0.05)^2} = \frac{0.25}{0.00005} = \mathbf{5{,}000}$.
2. **Hoeffding's Inequality:** $2 e^{-2 N (0.05)^2} \le 0.02 \implies e^{-0.005 N} \le 0.01 \implies N \ge \frac{\ln(100)}{0.005} \approx \frac{4.6052}{0.005} = \mathbf{922}$.
Hoeffding needs **$5.4\times$ fewer samples**!

### Numerical 2: Central Limit Theorem (CLT) Probability
Let $X_1, \dots, X_{100}$ be i.i.d. with $\mu = 10$ and $\sigma = 2$. Using CLT, approximate $P(\bar{X}_{100} \ge 10.4)$.

**Solution:**
By CLT, $\bar{X}_{100} \approx \mathcal{N}\left(10,\; \frac{2^2}{100}\right) = \mathcal{N}(10,\; 0.04)$, so standard error is $\frac{\sigma}{\sqrt{N}} = \frac{2}{10} = 0.2$.

$$
z = \frac{10.4 - 10}{0.2} = 2.0 \implies P(\bar{X}_{100} \ge 10.4) \approx P(Z \ge 2.0) \approx 0.0228 \text{ (2.28\%)}
$$

---

### Numerical 3: Markov's Inequality Bound

An algorithm's runtime $T \ge 0$ has expected value $\mathbb{E}[T] = 12\text{ ms}$. Bound $P(T \ge 60\text{ ms})$ using Markov's inequality.

**Solution:**

$$
P(T \ge 60) \le \frac{\mathbb{E}[T]}{60} = \frac{12}{60} = \mathbf{0.20\text{ (20\%)}}
$$

### Numerical 4: Union Bound + Hoeffding for Model Selection

You evaluate $M = 100$ candidate classifiers on a validation set of $N = 1{,}000$ samples ($0/1$ loss in $[0, 1]$). Bound the probability that *any* model's validation error differs from its true risk by $\ge 0.05$.

**Solution:**

$$
P(\exists h : |\hat{R}(h) - R(h)| \ge 0.05) \le M \cdot 2 e^{-2 N (0.05)^2} = 200 e^{-2(1000)(0.0025)} = 200 e^{-5} \approx 200(0.006738) \approx \mathbf{1.3476}
$$

(With $N = 2{,}000$, this drops to $200 e^{-10} \approx \mathbf{0.0091} < 1\%$!)

---

## 6. Common Pitfalls & Summary Checklist

- **Pitfall 1 — Applying Markov to Negative Random Variables:** Markov's inequality $P(X \ge a) \le \mathbb{E}[X]/a$ **fails** if $X$ can be negative (e.g., if $\mathbb{E}[X] < 0$, the RHS is negative!).
- **Pitfall 2 — Missing Factor of 2 in Two-Sided Hoeffding:** One-sided $P(\bar{X}_N - \mu \ge t) \le e^{-2Nt^2}$; two-sided $P(|\bar{X}_N - \mu| \ge t) \le 2e^{-2Nt^2}$ via Union Bound.

**Checklist:**
- [ ] Prove Markov's and Chebyshev's inequalities from first principles.
- [ ] Compute PAC sample complexity $N \ge \frac{1}{2\epsilon^2}\ln(2/\delta)$ and CLT z-scores.
- [ ] Run [week10_concentration_pytorch.py](week10_concentration_pytorch.py) to compare empirical tail decay against Markov, Chebyshev, and Hoeffding.
