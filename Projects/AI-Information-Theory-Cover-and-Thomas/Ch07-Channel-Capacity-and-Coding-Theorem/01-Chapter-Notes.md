# Chapter 7: Channel Capacity & Shannon's Channel Coding Theorem

> **Reference:** Cover & Thomas, *Elements of Information Theory*, Ch. 7  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch07_capacity.py](ch07_capacity.py)

---

## 7.1 Discrete Memoryless Channels & Channel Capacity

A **Discrete Memoryless Channel (DMC)** takes input $X \in \mathcal{X}$ and outputs noisy $Y \in \mathcal{Y}$ via transition matrix $p(y \mid x)$.
How fast can we send bits reliably without errors? **Channel Capacity**:

$$
C = \max_{p(x)} I(X; Y) \quad \text{bits per channel use}
$$

### Classic Channel Capacities
1. **Noiseless Binary Channel ($Y = X$):** $C = 1$ bit/use.
2. **Binary Symmetric Channel ($\text{BSC}(p)$, flips bit with prob $p$):**
   $I(X; Y) = H(Y) - H(Y \mid X) = H(Y) - H_2(p) \le 1 - H_2(p)$, achieved by uniform $p(x) = (0.5, 0.5)$:

$$
C_{\text{BSC}(p)} = 1 - H_2(p)
$$

3. **Binary Erasure Channel ($\text{BEC}(\alpha)$, erases bit to `?` with prob $\alpha$):**

$$
C_{\text{BEC}(\alpha)} = 1 - \alpha
$$

---

## 7.2 Jointly Typical Sequences & Channel Coding Theorem

- **Shannon's Noisy Channel Coding Theorem:** Every rate $R < C$ is **achievable** (random coding + jointly typical decoding drives error probability $P_e^{(n)} \to 0$ as block length $n \to \infty$!). Conversely, for any $R > C$, $P_e^{(n)}$ cannot go to $0$ (by Fano's Inequality!).
- **Why random coding works:** Out of $2^{n H(Y)}$ typical output sequences, each input $X^n$ produces a fan of $2^{n H(Y \mid X)}$ typical outputs. How many non-overlapping fans can we pack?

$$
\frac{2^{n H(Y)}}{2^{n H(Y \mid X)}} = 2^{n (H(Y) - H(Y \mid X))} = 2^{n I(X; Y)} \le 2^{n C}
$$

---

## 7.3 Step-by-Step "Trivial" Details Explained

- **Why is $H(Y \mid X) = H_2(p)$ for the $\text{BSC}(p)$ regardless of input $p(x)$?**
  Whether you send $X = 0$ or $X = 1$, the output $Y$ equals $X$ with prob $1 - p$ and $1 - X$ with prob $p$. So $H(Y \mid X = 0) = H_2(p)$ and $H(Y \mid X = 1) = H_2(p)$. Averaging over $p(x)$ always gives $p(0)H_2(p) + p(1)H_2(p) = H_2(p)$!
- **Why is $C = 1 - \alpha$ for the Binary Erasure Channel ($\text{BEC}(\alpha)$)?**
  Wait for a fraction $1 - \alpha$ of bits to arrive **completely uncorrupted**, and $\alpha$ of bits to arrive as `?`. With feedback or coding, you lose only the $\alpha$ erased fraction, leaving $1 - \alpha$ bits/use!
