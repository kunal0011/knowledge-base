# Chapter 5: Solved Numericals (All Problem Varieties)

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch05_continuous.py](ch05_continuous.py)

---

### Type 1: PDF Normalization, CDF & Continuous LOTUS
**Problem:** Let $f_X(x) = c x^2$ on $[0, 2]$ and $0$ otherwise. Find $c$, $P(X > 1)$, $\mathbb{E}[X]$, and $\operatorname{Var}(X)$.

**Solution:**
- $\int_0^2 c x^2 \, dx = c \left[\frac{x^3}{3}\right]_0^2 = \frac{8c}{3} = 1 \implies c = \frac{3}{8}$.
- $P(X > 1) = \int_1^2 \frac{3}{8} x^2 \, dx = \frac{1}{8}[x^3]_1^2 = \frac{7}{8}$.
- $\mathbb{E}[X] = \int_0^2 x \cdot \frac{3}{8} x^2 \, dx = \frac{3}{8}\left[\frac{x^4}{4}\right]_0^2 = \frac{3}{8} \cdot 4 = 1.5$.
- $\mathbb{E}[X^2] = \int_0^2 \frac{3}{8} x^4 \, dx = \frac{3}{8} \cdot \frac{32}{5} = \frac{12}{5} = 2.4 \implies \operatorname{Var}(X) = 2.4 - 1.5^2 = 0.15$.

---

### Type 2: Universality of the Uniform (Generating $\operatorname{Expo}(\lambda)$)
**Problem:** Given $U \sim \operatorname{Unif}(0, 1)$, construct an $\operatorname{Expo}(\lambda)$ RV.

**Solution:**
CDF is $F(x) = 1 - e^{-\lambda x} = u \implies e^{-\lambda x} = 1 - u \implies x = -\frac{1}{\lambda}\ln(1 - u)$.
Since $1 - U \sim \operatorname{Unif}(0, 1)$ as well, $X = -\frac{1}{\lambda}\ln(U) \sim \operatorname{Expo}(\lambda)$!

---

### Type 3: Normal Standardization & Symmetry
**Problem:** If $X \sim \mathcal{N}(100, 15^2)$, find $P(85 < X < 130)$ given $\Phi(1) \approx 0.8413, \Phi(2) \approx 0.9772$.

**Solution:**
Standardize: $z_1 = \frac{85 - 100}{15} = -1$, $z_2 = \frac{130 - 100}{15} = 2$.
Using $\Phi(-1) = 1 - \Phi(1) \approx 0.1587$:

$$
P(85 < X < 130) = \Phi(2) - \Phi(-1) \approx 0.9772 - 0.1587 = 0.8185
$$

---

### Type 4: Exponential Memorylessness
**Problem:** Bus waiting time $T \sim \operatorname{Expo}(\lambda = 1/10)$ (mean 10 min). You already waited 15 min without a bus. What is $P(T > 25 \mid T > 15)$ and $\mathbb{E}[T \mid T > 15]$?

**Solution:**
By memorylessness, the remaining wait $T - 15 \mid (T > 15) \sim \operatorname{Expo}(1/10)$:
- $P(T > 25 \mid T > 15) = P(T > 10) = e^{-10/10} = e^{-1} \approx 0.3679$.
- $\mathbb{E}[T \mid T > 15] = 15 + \mathbb{E}[T] = 15 + 10 = 25$ minutes.
