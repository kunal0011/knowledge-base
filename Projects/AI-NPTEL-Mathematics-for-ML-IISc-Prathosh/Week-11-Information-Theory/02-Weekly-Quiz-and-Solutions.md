# Week 11: Weekly Quiz & Detailed Solutions

> **Topic:** Entropy, Cross-Entropy, KL Divergence, Mutual Information & Data Processing Inequality  
> **Instructions:** Solve all 6 questions before expanding the solutions.

---

### Question 1
Which property is **FALSE** for the Kullback-Leibler divergence $D_{\text{KL}}(P \| Q)$?
- (A) $D_{\text{KL}}(P \| Q) \ge 0$ for all distributions $P, Q$.
- (B) $D_{\text{KL}}(P \| Q) = 0 \iff P = Q$ almost everywhere.
- (C) $D_{\text{KL}}(P \| Q) = D_{\text{KL}}(Q \| P)$ for all $P, Q$.
- (D) $H(P, Q) = H(P) + D_{\text{KL}}(P \| Q)$.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(C)**

**Step-by-Step Explanation:**
KL divergence is strictly **asymmetric**: in general, $D_{\text{KL}}(P \| Q) \neq D_{\text{KL}}(Q \| P)$, which is why it is a divergence rather than a distance metric.

</details>

---

### Question 2 (Numerical)
Let $P = [0.5, 0.5]$ and $Q = [0.25, 0.75]$. Compute $D_{\text{KL}}(P \| Q)$ in **bits** ($\log_2$). *(Round to 4 decimal places.)*

<details>
<summary>Show Solution</summary>

**Correct Answer:** **`0.2075` bits**

**Step-by-Step Explanation:**

$$
D_{\text{KL}}(P \| Q) = 0.5\log_2\left(\frac{0.5}{0.25}\right) + 0.5\log_2\left(\frac{0.5}{0.75}\right) = 0.5\log_2(2) + 0.5\log_2\left(\frac{2}{3}\right)
$$

$$
= 0.5(1) + 0.5(1 - \log_2 3) = 1 - 0.5(1.58496) = 1 - 0.79248 = 0.20752 \approx 0.2075 \text{ bits}
$$

</details>

---

### Question 3 (Numerical)
Suppose $H(X) = 2.5$ bits, $H(Y) = 3.0$ bits, and the joint entropy is $H(X, Y) = 4.2$ bits. Compute the **Mutual Information** $I(X; Y)$ and the **Conditional Entropy** $H(X \mid Y)$.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **$I(X; Y) = 1.3$ bits, $H(X \mid Y) = 1.2$ bits**

**Step-by-Step Explanation:**
1. $I(X; Y) = H(X) + H(Y) - H(X, Y) = 2.5 + 3.0 - 4.2 = 1.3$ bits.
2. $H(X \mid Y) = H(X) - I(X; Y) = 2.5 - 1.3 = 1.2$ bits.
*(Check: $H(X, Y) = H(Y) + H(X \mid Y) = 3.0 + 1.2 = 4.2$ bits!)*

</details>

---

### Question 4
If a multimodal target $P(x)$ is approximated by a single unimodal Gaussian $Q_\theta(x)$ via **Reverse KL** minimization $\min_\theta D_{\text{KL}}(Q_\theta \| P)$, how does $Q_\theta$ behave?
- (A) It stretches across all modes of $P$, placing mass in low-density regions between modes (mode-covering).
- (B) It locks onto a single high-density mode of $P$ and avoids regions where $P(x) \approx 0$ (mode-seeking / zero-forcing).
- (C) It collapses to a uniform distribution.
- (D) It behaves identically to Forward KL.

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
Reverse KL integrates $\int Q(x) \log \frac{Q(x)}{P(x)} dx$. Any region where $P(x) \to 0$ with $Q(x) > 0$ incurs an infinite penalty, forcing $Q$ to stay inside a single mode of $P$ rather than bridging across low-density valleys.

</details>

---

### Question 5
Suppose $X \to Y \to Z$ is a Markov chain (e.g., $X$ is an image, $Y$ is a neural representation, $Z$ is a compressed representation). What does the **Data Processing Inequality (DPI)** state?
- (A) $I(X; Z) \ge I(X; Y)$
- (B) $I(X; Z) \le I(X; Y)$
- (C) $H(Z) \ge H(X)$
- (D) $I(X; Z) = 0$

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(B)**

**Step-by-Step Explanation:**
No deterministic or stochastic post-processing $Y \to Z$ can increase mutual information with $X$: $I(X; Z) \le I(X; Y)$.

</details>

---

### Question 6
If discrete random variables $X$ and $Y$ are **statistically independent**, what is $I(X; Y)$?
- (A) $1$
- (B) $H(X)$
- (C) $0$
- (D) $H(X) + H(Y)$

<details>
<summary>Show Solution</summary>

**Correct Answer:** **(C)**

**Step-by-Step Explanation:**
When $X \perp Y$, $P(X, Y) = P(X)P(Y)$, so $I(X; Y) = D_{\text{KL}}(P(X, Y) \| P(X)P(Y)) = 0$ (and $H(X \mid Y) = H(X)$).

</details>
