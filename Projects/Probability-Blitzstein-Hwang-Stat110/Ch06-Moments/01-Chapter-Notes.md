# Chapter 6: Moments and Moment Generating Functions (MGFs)

> **Reference:** Blitzstein & Hwang, *Introduction to Probability*, Ch. 6  
> **Solved Numericals:** [02-Solved-Numericals.md](02-Solved-Numericals.md) | **Lab:** [ch06_moments.py](ch06_moments.py)

---

## 6.1 Moments, Skewness & Kurtosis

- **$k$-th Moment:** $\mu_k' = \mathbb{E}[X^k]$.
- **$k$-th Central Moment:** $\mathbb{E}[(X - \mu)^k]$ (2nd central moment = Variance $\sigma^2$).
- **Skewness** (asymmetry): $\operatorname{Skew}(X) = \mathbb{E}\!\left[\left(\frac{X-\mu}{\sigma}\right)^3\right]$ ($0$ for symmetric distributions like Normal).
- **Kurtosis** (tail heaviness): $\operatorname{Kurt}(X) = \mathbb{E}\!\left[\left(\frac{X-\mu}{\sigma}\right)^4\right] - 3$ ($0$ excess kurtosis for Normal).

---

## 6.2 Moment Generating Functions (MGFs)

### Beginner's Intuition: Packaging *All* Moments into One Function
Instead of computing $\mathbb{E}[X], \mathbb{E}[X^2], \mathbb{E}[X^3], \dots$ one integral at a time, package them all into a single power series using $e^{tX} = 1 + tX + \frac{t^2 X^2}{2!} + \dots$:

$$
M_X(t) = \mathbb{E}[e^{tX}]
$$

(assuming $M_X(t)$ is finite on an open interval around $t = 0$).

### Three Superpowers of MGFs
1. **Extract Any Moment by Differentiating at $t = 0$:**

$$
M_X^{(n)}(0) = \mathbb{E}[X^n]
$$

2. **Uniqueness (Fingerprint):** If $M_X(t) = M_Y(t)$ on an open interval around $0$, then $X$ and $Y$ have the **exact same distribution**!
3. **Sums of Independent RVs Become Multiplication!** If $X$ and $Y$ are independent:

$$
M_{X + Y}(t) = \mathbb{E}[e^{t(X+Y)}] = \mathbb{E}[e^{tX} e^{tY}] = M_X(t) M_Y(t)
$$

*(And for affine scaling: $M_{aX + b}(t) = e^{bt} M_X(at)$.)*

### Reference Table of MGFs
| Distribution | $M_X(t)$ |
| :--- | :---: |
| $\operatorname{Bern}(p)$ | $q + p e^t$ |
| $\operatorname{Bin}(n, p)$ | $(q + p e^t)^n$ |
| $\operatorname{Pois}(\lambda)$ | $e^{\lambda(e^t - 1)}$ |
| $\operatorname{Expo}(\lambda)$ | $\frac{\lambda}{\lambda - t}$ ($t < \lambda$) |
| $\mathcal{N}(\mu, \sigma^2)$ | $\exp\!\left(\mu t + \frac{1}{2}\sigma^2 t^2\right)$ |

---

## 6.3 Step-by-Step "Trivial" Details Explained

- **Why does differentiating $M_X(t) = \mathbb{E}[e^{tX}]$ at $t = 0$ give $\mathbb{E}[X^n]$?**
  Differentiating $e^{tX}$ with respect to $t$ ($X$ is held fixed!) pulls down a factor of $X$ each time: $\frac{d^n}{dt^n} e^{tX} = X^n e^{tX}$. Now plug in $t = 0$: $e^{0 \cdot X} = 1$, leaving $\mathbb{E}[X^n \cdot 1] = \mathbb{E}[X^n]$!
- **Why does $M_{aX + b}(t) = e^{bt} M_X(at)$?**
  Plug $aX + b$ directly into the definition:

$$
M_{aX + b}(t) = \mathbb{E}[e^{t(aX + b)}] = \mathbb{E}[e^{bt} e^{(at)X}] = e^{bt} \mathbb{E}[e^{(at)X}] = e^{bt} M_X(at)
$$

  (Since $e^{bt}$ is a constant, it pulls right outside $\mathbb{E}[\cdot]$!)
- **Why does $M_{X+Y}(t) = M_X(t) M_Y(t)$ require independence?**
  Because $\mathbb{E}[e^{tX} e^{tY}] = \mathbb{E}[e^{tX}]\mathbb{E}[e^{tY}]$ uses $\mathbb{E}[UV] = \mathbb{E}[U]\mathbb{E}[V]$, which **only** holds when $X$ and $Y$ are independent!
