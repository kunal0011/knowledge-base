# Chapters 9–10: Gaussian Channel, Water-Filling & Rate-Distortion

> **Reference:** Cover & Thomas, *Elements of Information Theory*, Ch. 9–10  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch09_10_awgn_rd.py](ch09_10_awgn_rd.py)

---

## 1. The Gaussian (AWGN) Channel & Shannon–Hartley Theorem (Chapter 9)

Output $Y = X + Z$, where $Z \sim \mathcal{N}(0, N)$ is independent noise and input power is constrained by $\mathbb{E}[X^2] \le P$.
Since $h(Y \mid X) = h(Z) = \frac{1}{2}\ln(2\pi e N)$ and $\operatorname{Var}(Y) \le P + N$, the **Gaussian input $X \sim \mathcal{N}(0, P)$** maximizes $h(Y)$:

$$
C = \frac{1}{2} \log_2\!\left(1 + \frac{P}{N}\right) \text{ bits/transmission}, \qquad \text{Bandlimited } W\text{ Hz: } C = W \log_2\!\left(1 + \frac{P}{N_0 W}\right) \text{ bits/sec}
$$

### Parallel Gaussian Channels & Water-Filling
With $k$ parallel sub-channels $Y_j = X_j + Z_j$ ($Z_j \sim \mathcal{N}(0, N_j)$) and total power $\sum_{j=1}^k P_j \le P$:
Using KKT multipliers, the capacity-maximizing power allocation is **Water-Filling**:

$$
P_j^* = \max(0, \; \nu - N_j), \qquad \sum_{j=1}^k P_j^* = P
$$

*Intuition:* Pour total water $P$ into a vessel whose floor heights are the noise variances $N_j$; deeper (cleaner) channels get more power, and channels noisier than the water level $\nu$ get $0$!

---

## 2. Rate-Distortion Theory (Chapter 10)

How many bits/symbol $R(D)$ do you need to compress a source $X$ with average distortion $\mathbb{E}[d(X, \hat{X})] \le D$?
- **Gaussian Source $X \sim \mathcal{N}(0, \sigma^2)$ with squared error $d(x, \hat{x}) = (x - \hat{x})^2$:**

$$
R(D) = \begin{cases} \frac{1}{2} \log_2 \frac{\sigma^2}{D} & 0 \le D \le \sigma^2 \\ 0 & D > \sigma^2 \end{cases}
$$

*(For $D > \sigma^2$, just output $\hat{X} = 0$ using $0$ bits and get distortion $\sigma^2 \le D$!)*

---

## 3. Step-by-Step "Trivial" Details Explained

- **Why is $h(Y \mid X) = h(Z)$ in the AWGN channel $Y = X + Z$?**
  Once you know $X = x$, $Y = x + Z$ is just a constant shift of $Z$. Since differential entropy is **translation-invariant** ($h(x + Z) = h(Z)$), $h(Y \mid X = x) = h(Z)$ for every $x$!
