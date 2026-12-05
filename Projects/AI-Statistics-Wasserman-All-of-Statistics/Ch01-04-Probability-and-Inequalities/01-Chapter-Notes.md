# Chapters 1–4: Probability Foundations & Concentration Inequalities

> **Reference:** Wasserman, *All of Statistics*, Ch. 1–4  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch01_04_inequalities.py](ch01_04_inequalities.py)

---

## 1. Probability vs. Statistics: What's the Difference?

### Beginner's Intuition: Forward vs. Inverse Problems
- **Probability (Forward):** You **know** the data-generating process (e.g., a fair coin, $p = 0.5$), and you predict what data $X$ will look like.
- **Statistics (Inverse):** You **observe** the data $X_1, \dots, X_n$, and you work backward to infer the unknown process $P$ (or parameter $\theta$)!

In Chapters 1–3, Wasserman rapidly summarizes probability spaces, RVs, CDFs, expectation, and variance. Chapter 4 is where statistics truly begins: **how far can a random variable or sample average stray from its mean?**

---

## 2. Concentration Inequalities (Chapter 4)

### Why Do Statisticians Love Inequalities?
In real problems, you almost never know the exact distribution of your data. Concentration inequalities give **worst-case, distribution-free guarantees** on how often an estimate can be badly wrong!

### 1. Markov's Inequality (Only Needs $X \ge 0$ and $\mathbb{E}[X]$)

$$
P(X \ge t) \le \frac{\mathbb{E}[X]}{t} \quad (t > 0)
$$

*Intuition:* A non-negative quantity cannot have lots of mass far above its average without pulling the average up.

### 2. Chebyshev's Inequality (Adds Variance $\sigma^2$)
Apply Markov to $(X - \mu)^2 \ge 0$:

$$
P(|X - \mu| \ge t) \le \frac{\sigma^2}{t^2}, \qquad P(|\bar{X}_n - \mu| \ge \epsilon) \le \frac{\sigma^2}{n \epsilon^2}
$$

*Limitation:* Decays only polynomially ($O(1/n)$) with sample size $n$.

### 3. Hoeffding's Inequality (Exponentially Tight for Bounded RVs!)
If $X_1, \dots, X_n$ are independent with $a_i \le X_i \le b_i$:

$$
P(|\bar{X}_n - \mathbb{E}[\bar{X}_n]| \ge \epsilon) \le 2 \exp\!\left( -\frac{2 n^2 \epsilon^2}{\sum_{i=1}^n (b_i - a_i)^2} \right)
$$

For i.i.d. $X_i \in [0, 1]$ (like coin flips or bounded losses in ML):

$$
P(|\bar{X}_n - \mu| \ge \epsilon) \le 2 e^{-2 n \epsilon^2}
$$

**Why is Hoeffding a breakthrough?** Error probability shrinks **exponentially** in $n$ ($e^{-2n\epsilon^2}$ instead of $1/n$)! This is the engine behind PAC learning and generalization bounds.

### 4. Mill's Inequality (Gaussian Tail Bound)
For $Z \sim \mathcal{N}(0, 1)$ and $t > 0$: $P(|Z| > t) \le \sqrt{\frac{2}{\pi}} \frac{e^{-t^2/2}}{t}$.

---

## 3. Step-by-Step "Trivial" Details Explained

- **Why is there a factor of $2$ in Hoeffding's $P(|\bar{X}_n - \mu| \ge \epsilon) \le 2 e^{-2n\epsilon^2}$?**
  Hoeffding first proves the **one-sided** bound $P(\bar{X}_n - \mu \ge \epsilon) \le e^{-2n\epsilon^2}$ (and symmetrically $P(\bar{X}_n - \mu \le -\epsilon) \le e^{-2n\epsilon^2}$). Since $|\bar{X}_n - \mu| \ge \epsilon$ is the union of those two tails, the union bound $P(A \cup B) \le P(A) + P(B)$ gives $2 e^{-2n\epsilon^2}$.
- **Why does Hoeffding scale as $e^{-2n\epsilon^2}$ while Chebyshev scales as $\frac{\sigma^2}{n\epsilon^2}$?**
  Chebyshev only uses the **2nd moment** ($\sigma^2$), which allows heavy-tailed outliers. Hoeffding uses boundedness $X_i \in [a_i, b_i]$, which guarantees **all** moments exist and bounds $\mathbb{E}[e^{t(X_i - \mu_i)}] \le e^{t^2(b_i - a_i)^2 / 8}$ (Hoeffding's Lemma), turning $1/n$ into $e^{-cn}$!
