# Week 11: Information Theory — Entropy, KL Divergence, Mutual Information, and Data Processing Inequality

> **Course:** Mathematics for Machine Learning (IISc Bengaluru — Prof. A. P. Prathosh NPTEL Style)  
> **Prerequisites:** [Week 10: Concentration Inequalities](../Week-10-Inequalities-and-Asymptotics/01-Lecture-Notes.md)  
> **Companion Lab:** [week11_info_theory_pytorch.py](week11_info_theory_pytorch.py)

---

## 1. Intuition & Motivation (101 Story)

How much "surprise" or "uncertainty" is inside a probability distribution?
- If a coin is **100% biased** ($P(\text{H}) = 1$), flipping it tells you **0 bits** of new information—you already knew the outcome!
- If a coin is **fair** ($P(\text{H}) = P(\text{T}) = 0.5$), flipping it resolves **1 bit** of uncertainty.
- If a 4-sided die is uniform ($1/4$ each), each roll carries $\log_2(4) = 2$ bits.

In **1948**, **Claude Shannon** founded Information Theory by quantifying information as $-\log p(x)$, expected uncertainty as **Entropy** $H(X)$, the coding penalty of using the wrong distribution $Q$ instead of true $P$ as **KL Divergence** $D_{\text{KL}}(P \| Q)$, and the shared information between two variables as **Mutual Information** $I(X; Y)$. Almost every modern ML loss—Cross-Entropy, VAE ELBO, GAN JS divergence, PPO/DPO KL penalties, and InfoNCE contrastive learning—is pure Information Theory!

---

## 2. Key Idea & Geometric Interpretation

### 2.1 Entropy, Cross-Entropy, and KL Divergence
- **Shannon Entropy $H(P)$:** Minimum average bits per symbol needed to losslessly compress data from $P$:

$$
H(P) = -\sum_x p(x) \log p(x) = \mathbb{E}_{x \sim P}[-\log p(x)] \ge 0
$$

- **Cross-Entropy $H(P, Q)$:** Average bits per symbol used when data comes from $P$, but you build your compression code assuming $Q$:

$$
H(P, Q) = -\sum_x p(x) \log q(x) = H(P) + D_{\text{KL}}(P \| Q)
$$

- **KL Divergence (Relative Entropy) $D_{\text{KL}}(P \| Q)$:** The **extra** bits wasted by assuming $Q$ instead of $P$:

$$
D_{\text{KL}}(P \| Q) = \sum_x p(x) \log \frac{p(x)}{q(x)} = \mathbb{E}_{x \sim P}\left[\log \frac{p(x)}{q(x)}\right]
$$

### 2.2 Asymmetry of KL: Forward KL (Mode-Covering) vs. Reverse KL (Mode-Seeking)
Because $D_{\text{KL}}(P \| Q) \neq D_{\text{KL}}(Q \| P)$:
- **Forward KL $\min_Q D_{\text{KL}}(P \| Q)$:** Integrates under $P$. Wherever $P(x) > 0$, $Q(x)$ **must** be $> 0$ (otherwise $\log(P/0) = +\infty$!). Thus $Q$ stretches to **cover all modes** of $P$ (**zero-avoiding / mode-covering** — used in MLE / Cross-Entropy!).
- **Reverse KL $\min_Q D_{\text{KL}}(Q \| P)$:** Integrates under $Q$. Wherever $P(x) \approx 0$, $Q(x)$ must be $0$ (**zero-forcing / mode-seeking** — used in Variational Inference / VAEs, locking onto one mode of $P$ if $Q$ is unimodal!).

---

## 3. Mathematical Formulation & Complete Derivations

### 3.1 Proof of Gibbs' Inequality ($D_{\text{KL}}(P \| Q) \ge 0$)
**Theorem:** For any two probability distributions $P, Q$, $D_{\text{KL}}(P \| Q) \ge 0$, with equality **iff** $P = Q$ almost everywhere.

**Proof (via Jensen's Inequality):** Since $-\ln(\cdot)$ is **strictly convex** on $(0, \infty)$:

$$
D_{\text{KL}}(P \| Q) = \mathbb{E}_{x \sim P}\left[-\ln \frac{q(x)}{p(x)}\right] \ge -\ln \left(\mathbb{E}_{x \sim P}\left[\frac{q(x)}{p(x)}\right]\right) = -\ln\left(\sum_{x : p(x) > 0} p(x) \frac{q(x)}{p(x)}\right) = -\ln\left(\sum_{x} q(x)\right) \ge -\ln(1) = 0
$$

Because $-\ln$ is *strictly* convex, equality holds iff $\frac{q(x)}{p(x)}$ is constant on the support of $P$ (and $\sum q(x) = 1$), i.e., $q(x) = p(x)$ everywhere! $\qquad \blacksquare$

### 3.2 Mutual Information $I(X; Y)$ & Chain Rules
**Mutual Information** measures the reduction in uncertainty about $X$ after observing $Y$:

$$
I(X; Y) = D_{\text{KL}}\big(P(X, Y) \,\|\, P(X)P(Y)\big) = H(X) - H(X \mid Y) = H(Y) - H(Y \mid X) = H(X) + H(Y) - H(X, Y)
$$

Key properties:
- **Symmetric:** $I(X; Y) = I(Y; X) \ge 0$, and $I(X; Y) = 0 \iff X \perp Y$ (independent!).
- **Conditioning Reduces Entropy:** $H(X \mid Y) \le H(X)$ (since $I(X; Y) \ge 0$).

### 3.3 Data Processing Inequality (DPI)
Suppose $X \to Y \to Z$ forms a **Markov Chain** (i.e., $Z$ is computed purely from $Y$, conditionally independent of $X$ given $Y$: $X \perp Z \mid Y$).
**Theorem:** Processing $Y$ into $Z$ can **never create new information** about $X$:

$$
I(X; Z) \le I(X; Y)
$$

**Proof:** By the Chain Rule for Mutual Information applied two ways to $I(X; Y, Z)$:

$$
I(X; Y, Z) = I(X; Z) + I(X; Y \mid Z) = I(X; Y) + \underbrace{I(X; Z \mid Y)}_{= 0 \text{ (Markov!)}} = I(X; Y)
$$

Since $I(X; Y \mid Z) \ge 0$, we immediately obtain $I(X; Z) \le I(X; Y)$! $\qquad \blacksquare$

---

## 4. Research Context & Landmark References

| Reference | Authors / Year | Relevance to ML |
| :--- | :--- | :--- |
| **A Mathematical Theory of Communication** | Claude Shannon (1948) | Founded Information Theory (Entropy, Channel Capacity, Source Coding). |
| **Elements of Information Theory** | Cover & Thomas (2006) | Definitive textbook covering KL, DPI, Fano's Inequality, and MaxEnt. |
| **InfoNCE / Contrastive Learning** | van den Oord et al. (2018) | Maximizes a lower bound on Mutual Information $I(X; Y)$ between positive pairs. |

---

## 5. Worked Numericals

### Numerical 1: Entropy, Cross-Entropy, and KL Divergence (Base 2 Bits)
Let $P = [0.5, 0.5]$ and $Q = [0.75, 0.25]$. Compute $H(P)$, $H(P, Q)$, and $D_{\text{KL}}(P \| Q)$ in **bits** ($\log_2$).

**Solution:**
1. $H(P) = -0.5\log_2(0.5) - 0.5\log_2(0.5) = 0.5(1) + 0.5(1) = \mathbf{1.0\text{ bit}}$.
2. $H(P, Q) = -0.5\log_2(0.75) - 0.5\log_2(0.25) = -0.5(\log_2 3 - 2) - 0.5(-2) = 2 - 0.5\log_2 3 \approx 2 - 0.5(1.5850) = \mathbf{1.2075\text{ bits}}$.
3. $D_{\text{KL}}(P \| Q) = H(P, Q) - H(P) = 1.2075 - 1.0 = \mathbf{0.2075\text{ bits}}$.

### Numerical 2: Mutual Information of a Symmetric Binary Channel
Let $X \sim \text{Bernoulli}(0.5)$ pass through a channel that flips the bit with probability $\epsilon = 0.1$ ($Y = X \oplus Z$ where $Z \sim \text{Bernoulli}(0.1)$ independent of $X$). Compute $I(X; Y)$ in bits.

**Solution:**
1. By symmetry, $Y \sim \text{Bernoulli}(0.5)$, so $H(Y) = 1.0$ bit.
2. Given $X$, $Y$ has uncertainty $H(Y \mid X) = H(Z) = H_2(0.1) = -0.1\log_2(0.1) - 0.9\log_2(0.9) \approx 0.3322 + 0.1368 = 0.4690$ bits.
3. $I(X; Y) = H(Y) - H(Y \mid X) = 1.0 - 0.4690 = \mathbf{0.5310\text{ bits}}$.

---

### Numerical 3: Asymmetry of KL Divergence ($D_{\text{KL}}(P \| Q) \neq D_{\text{KL}}(Q \| P)$)

Let $P = [0.9, 0.1]$ and $Q = [0.5, 0.5]$. Compute $D_{\text{KL}}(P \| Q)$ vs. $D_{\text{KL}}(Q \| P)$ in **bits** ($\log_2$).

**Solution:**
- $D_{\text{KL}}(P \| Q) = 0.9\log_2(1.8) + 0.1\log_2(0.2) \approx 0.9(0.8480) + 0.1(-2.3219) = \mathbf{0.5310\text{ bits}}$.
- $D_{\text{KL}}(Q \| P) = 0.5\log_2(0.5/0.9) + 0.5\log_2(5) \approx 0.5(-0.8480 + 2.3219) = \mathbf{0.7370\text{ bits}}$.

### Numerical 4: Jensen-Shannon Divergence ($D_{\text{JS}}$)

Using $P = [1, 0]$ and $Q = [0, 1]$ (disjoint supports!), $D_{\text{KL}}(P \| Q) = +\infty$, yet $M = \frac{P + Q}{2} = [0.5, 0.5]$ gives:

$$
D_{\text{JS}}(P \| Q) = \frac{1}{2}D_{\text{KL}}(P \| M) + \frac{1}{2}D_{\text{KL}}(Q \| M) = \frac{1}{2}(1\text{ bit}) + \frac{1}{2}(1\text{ bit}) = \mathbf{1.0\text{ bit}}
$$

---

## 6. Common Pitfalls & Summary Checklist

- **Pitfall 1 — Treating KL Divergence as a Distance Metric:** $D_{\text{KL}}(P \| Q)$ is **not** a metric: it is asymmetric ($D_{\text{KL}}(P \| Q) \neq D_{\text{KL}}(Q \| P)$) and violates the triangle inequality. (Use $\sqrt{D_{\text{JS}}}$ or Wasserstein distance for a true metric.)
- **Pitfall 2 — Differential Entropy Can Be Negative:** For continuous $X \sim \text{Uniform}(0, 0.5)$, $h(X) = \ln(0.5) < 0$! Discrete entropy $H(X) \ge 0$, whereas continuous differential entropy $h(X)$ can be negative (though $D_{\text{KL}} \ge 0$ and $I(X; Y) \ge 0$ remain non-negative!).

**Checklist:**
- [ ] Prove Gibbs' inequality $D_{\text{KL}}(P \| Q) \ge 0$ using Jensen's inequality.
- [ ] Explain Forward KL (mode-covering) vs. Reverse KL (mode-seeking) and prove the Data Processing Inequality.
- [ ] Run [week11_info_theory_pytorch.py](week11_info_theory_pytorch.py) to compute discrete/Gaussian KL and verify Forward vs. Reverse KL fitting.
