# Chapters 1–2: Entropy, KL Divergence, and Mutual Information

> **Reference:** Cover & Thomas, *Elements of Information Theory*, Ch. 1–2  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch01_02_entropy_kl.py](ch01_02_entropy_kl.py)

---

## 2.1 Entropy $H(X)$: Measuring Uncertainty in Bits

### Beginner's Intuition: "Average Number of Yes/No Questions"
Suppose an event $X = x$ happens with probability $p(x)$. How surprised are you when it happens?
- If $p(x) = 1$ (certain), surprise is $0$.
- If $p(x) = \frac{1}{8}$, it took $\log_2(8) = 3$ bits (3 fair coin flips!) to specify it.
The **Shannon Entropy** $H(X)$ is the **average surprise** (or minimum average bits per symbol):

$$
H(X) = -\sum_{x \in \mathcal{X}} p(x) \log_2 p(x) = \mathbb{E}_p\!\left[\log_2 \frac{1}{p(X)}\right] \ge 0
$$

*(By convention, $0 \log 0 = 0$ because $\lim_{p \to 0^+} p \log p = 0$.)*
- **Binary Entropy:** $H_2(p) = -p \log_2 p - (1-p)\log_2(1-p)$, peaking at $1$ bit when $p = 0.5$.
- **Maximum Entropy on $|\mathcal{X}|$ outcomes:** $0 \le H(X) \le \log_2 |\mathcal{X}|$ (maximized by the Uniform distribution!).

---

## 2.2 Joint Entropy, Conditional Entropy & Chain Rule

- **Joint Entropy:** $H(X, Y) = -\sum_{x, y} p(x, y) \log p(x, y)$ (total uncertainty of $(X, Y)$).
- **Conditional Entropy:** Average remaining uncertainty in $Y$ *after* observing $X$:

$$
H(Y \mid X) = \sum_x p(x) H(Y \mid X = x) = -\sum_{x, y} p(x, y) \log p(y \mid x)
$$

- **Chain Rule for Entropy:**

$$
H(X, Y) = H(X) + H(Y \mid X) = H(Y) + H(X \mid Y)
$$

---

## 2.3 KL Divergence $D(p \| q)$ & Mutual Information $I(X; Y)$

### KL Divergence (Relative Entropy)
Suppose the true distribution is $p(x)$, but you believe/compress using $q(x)$. How many **extra bits** do you waste on average?

$$
D(p \| q) = \sum_{x \in \mathcal{X}} p(x) \log \frac{p(x)}{q(x)} = \mathbb{E}_p\!\left[\log \frac{p(X)}{q(X)}\right]
$$

- **Information Inequality (Gibbs' Inequality):** $D(p \| q) \ge 0$, with equality **iff** $p(x) = q(x)$ everywhere!
- **Not a true distance:** $D(p \| q) \neq D(q \| p)$ (asymmetric!) and fails the triangle inequality.
- **Cross-Entropy Bridge:** $H(p, q) = -\sum p(x) \log q(x) = H(p) + D(p \| q)$. Minimizing Cross-Entropy loss over model $q_\theta$ is **literally minimizing $D(p_{\text{data}} \| q_\theta)$**!

### Mutual Information $I(X; Y)$
How much does knowing $X$ reduce uncertainty about $Y$? Equivalently, how far is the joint $p(x, y)$ from independence $p(x)p(y)$?

$$
I(X; Y) = D\big(p(x, y) \,\|\, p(x)p(y)\big) = H(X) - H(X \mid Y) = H(Y) - H(Y \mid X) = H(X) + H(Y) - H(X, Y)
$$

- **Symmetry & Non-negativity:** $I(X; Y) = I(Y; X) \ge 0$ ($= 0 \iff X \perp Y$).
- **Conditioning Reduces Entropy:** $H(X \mid Y) \le H(X)$ (on average, information never hurts!).

---

## 2.4 Data Processing Inequality (DPI) & Fano's Inequality

1. **Data Processing Inequality:** If $X \to Y \to Z$ forms a **Markov chain** ($X \perp Z \mid Y$), then:

$$
I(X; Y) \ge I(X; Z)
$$

   *Meaning:* No clever post-processing $Z = g(Y)$ can ever **create** new information about $X$!
2. **Fano's Inequality:** If you try to guess $X \in \mathcal{X}$ from $Y$ using $\hat{X} = g(Y)$ with error probability $P_e = P(\hat{X} \neq X)$, then:

$$
H_2(P_e) + P_e \log_2(|\mathcal{X}| - 1) \ge H(X \mid Y)
$$

---

## 2.5 Step-by-Step "Trivial" Details Explained

- **Why is $D(p \| q) \ge 0$? (1-Line Proof via Jensen's Inequality):**
  Since $-\log(u)$ is **strictly convex**, apply $\mathbb{E}[-\log U] \ge -\log(\mathbb{E}[U])$ to $U = \frac{q(X)}{p(X)}$ (over $p(x) > 0$):

$$
D(p \| q) = \mathbb{E}_p\!\left[-\log \frac{q(X)}{p(X)}\right] \ge -\log \mathbb{E}_p\!\left[\frac{q(X)}{p(X)}\right] = -\log \left(\sum_{p(x)>0} p(x) \frac{q(x)}{p(x)}\right) = -\log \left(\sum_{p(x)>0} q(x)\right) \ge -\log(1) = 0
$$

- **Why does $H(X, Y) = H(X) + H(Y \mid X)$ hold?**
  Plug $p(x, y) = p(x) p(y \mid x)$ into $-\sum_{x, y} p(x, y)\log p(x, y) = -\sum_{x,y} p(x,y)[\log p(x) + \log p(y|x)]$. The first sum collapses over $y$ to $-\sum_x p(x)\log p(x) = H(X)$, and the second is $H(Y \mid X)$!
