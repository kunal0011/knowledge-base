# Chapter 4: Entropy Rates of Stochastic Processes

> **Reference:** Cover & Thomas, *Elements of Information Theory*, Ch. 4  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch04_entropy_rates.py](ch04_entropy_rates.py)

---

## 4.1 Entropy Rate of a Stationary Process

When symbols $X_1, X_2, \dots$ are **dependent** (like English text or tokens in an LLM!), $H(X_1, \dots, X_n) < n H(X_1)$. The **Entropy Rate** measures the average new uncertainty per symbol:

$$
H(\mathcal{X}) = \lim_{n \to \infty} \frac{1}{n} H(X_1, X_2, \dots, X_n) = \lim_{n \to \infty} H(X_n \mid X_{n-1}, \dots, X_1)
$$

*(For any stationary process, both limits exist and are equal!)*

---

## 4.2 Entropy Rate of a Markov Chain

For a stationary Markov chain with transition matrix $P_{ij} = P(X_{n+1} = j \mid X_n = i)$ and stationary distribution $\pi$ ($\pi P = \pi$):

$$
H(\mathcal{X}) = H(X_2 \mid X_1) = -\sum_{i, j} \pi_i P_{ij} \log_2 P_{ij}
$$

- **Second Law of Thermodynamics (Markov Chains):** For a Markov chain with uniform stationary distribution (doubly stochastic $P$), entropy $H(X_n)$ is **non-decreasing** ($H(X_n) \le H(X_{n+1})$), and relative entropy $D(\mu_n \| \pi)$ **monotonically decreases** to $0$!

---

## 4.3 Step-by-Step "Trivial" Details Explained

- **Why does $H(X_n \mid X_{n-1}, \dots, X_1)$ collapse to $H(X_2 \mid X_1)$ for a Markov chain?**
  By the Markov property, $X_n$ depends **only** on $X_{n-1}$ (not $X_{n-2}, \dots, X_1$), so $H(X_n \mid X_{n-1}, \dots, X_1) = H(X_n \mid X_{n-1})$. By stationarity, $(X_{n-1}, X_n)$ has the exact same distribution as $(X_1, X_2)$, giving $H(X_2 \mid X_1)$!
- **Why does $D(\mu_n \| \pi)$ always decrease at each Markov step?**
  Because applying the transition matrix $P$ to $\mu_n$ and $\pi$ is a form of data processing! By convexity of KL divergence (Data Processing Inequality for Markov kernels), $D(\mu_n P \| \pi P) \le D(\mu_n \| \pi)$, and $\pi P = \pi$, so $D(\mu_{n+1} \| \pi) \le D(\mu_n \| \pi)$!
