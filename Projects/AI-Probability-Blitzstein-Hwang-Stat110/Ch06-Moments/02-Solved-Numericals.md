# Chapter 6: Solved Numericals (All Problem Varieties)

> **Notes:** [01-Chapter-Notes.md](01-Chapter-Notes.md) | **Lab:** [ch06_moments.py](ch06_moments.py)

---

### Type 1: Deriving Moments via MGF Derivatives
**Problem:** Using $M_X(t) = \frac{\lambda}{\lambda - t}$ for $X \sim \operatorname{Expo}(\lambda)$, find $\mathbb{E}[X]$ and $\mathbb{E}[X^2]$.

**Solution:**
Expand as a geometric series for $|t| < \lambda$:

$$
M_X(t) = \frac{1}{1 - t/\lambda} = \sum_{n=0}^\infty \left(\frac{t}{\lambda}\right)^n = \sum_{n=0}^\infty \frac{n!}{\lambda^n} \frac{t^n}{n!}
$$

Reading off the coefficient of $\frac{t^n}{n!}$ gives $\mathbb{E}[X^n] = \frac{n!}{\lambda^n}$!
In particular, $\mathbb{E}[X] = \frac{1}{\lambda}$ and $\mathbb{E}[X^2] = \frac{2}{\lambda^2} \implies \operatorname{Var}(X) = \frac{2}{\lambda^2} - \frac{1}{\lambda^2} = \frac{1}{\lambda^2}$.

---

### Type 2: Sum of Independent Normals & Poissons via MGFs
**Problem:** Let $X \sim \mathcal{N}(2, 9)$ and $Y \sim \mathcal{N}(-1, 16)$ be independent. Find the distribution of $W = 2X - Y + 5$.

**Solution:**
- $M_{2X}(t) = M_X(2t) = \exp(4t + \frac{1}{2}(36)t^2)$.
- $M_{-Y}(t) = M_Y(-t) = \exp(t + \frac{1}{2}(16)t^2)$.
- $M_W(t) = e^{5t} M_{2X}(t) M_{-Y}(t) = \exp\!\big((5 + 4 + 1)t + \frac{1}{2}(36 + 16)t^2\big) = \exp\!\big(10t + \frac{1}{2}(52)t^2\big)$.
By MGF uniqueness, $W \sim \mathcal{N}(10, 52)$.

---

### Type 3: Recognizing a Distribution from Its MGF
**Problem:** Suppose $M_X(t) = \frac{1}{4} e^{-t} + \frac{1}{2} + \frac{1}{4} e^{2t}$. Find the PMF of $X$ and $\mathbb{E}[X^3]$.

**Solution:**
Since $M_X(t) = \sum_x e^{tx} P(X = x)$:
$P(X = -1) = \frac{1}{4}$, $P(X = 0) = \frac{1}{2}$, $P(X = 2) = \frac{1}{4}$.
Then $\mathbb{E}[X^3] = (-1)^3 \frac{1}{4} + 0^3 \frac{1}{2} + 2^3 \frac{1}{4} = -\frac{1}{4} + 2 = \frac{7}{4}$.
